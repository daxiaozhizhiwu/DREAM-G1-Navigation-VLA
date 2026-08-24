#!/usr/bin/env python3
"""Mirror read-only G1 root/waist/arms/Dex3 state into OmniGibson."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.g1_state import G1_FK_SCHEMA_VERSION, G1State, resolve_joint_targets, xyzw_to_wxyz  # noqa: E402
from dream.twin.live_map_session import (  # noqa: E402
    LIVE_MAP_SESSION_SCHEMA_VERSION,
    LiveMapSessionContract,
)
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402
from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.coke_can_validation_demo import coke_can_object_configs  # noqa: E402
from dream.twin.g1_object_sync import object_estimate_in_sim  # noqa: E402
from dream.twin.map_reference_alignment import (  # noqa: E402
    MapReferenceAlignment,
    map_pose_from_reference,
)
from dream.twin.live_source_gate import require_live_source  # noqa: E402
from dream.twin.nvblox_mesh import (  # noqa: E402
    UsdMeshChunkRenderer,
    decode_mesh_update,
    filter_mesh_update_oriented_volumes,
    points_inside_oriented_volumes,
)
from dream.twin.pose_interpolator import MultiObjectPoseInterpolator  # noqa: E402
from dream.twin.scene_bootstrap import (  # noqa: E402
    DEFAULT_TABLE_CATEGORY,
    DEFAULT_TABLE_MODEL,
    DEFAULT_TABLE_SIZE_M,
    table_bbox_center_m,
    round_table_scene_object_configs,
    table_scene_object_configs,
)
from dream.twin.scene_evidence import (  # noqa: E402
    decode_scene_evidence,
    load_point_cloud_evidence,
    transform_cloud,
)


DEFAULT_G1_USD = Path(
    "/home/dream/.cache/dream_g1_sim_assets/extracted/assets/robots/"
    "g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0.usd"
)

REVIEWED_CLASS_COLORS: dict[str, list[float]] = {
    "table": [0.95, 0.62, 0.12, 0.30],
    "chair": [0.20, 0.62, 0.98, 0.28],
    "cabinet": [0.62, 0.38, 0.92, 0.28],
    "fridge": [0.20, 0.88, 0.70, 0.28],
    "fan": [0.92, 0.32, 0.38, 0.28],
    "television": [0.82, 0.82, 0.88, 0.32],
}


def safe_prim_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def reviewed_object_geometry(
    item: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a coherent reviewed OBB instead of mixing AABB axes and yaw."""

    bbox_min = np.asarray(item["bbox_min"], dtype=np.float64)
    bbox_max = np.asarray(item["bbox_max"], dtype=np.float64)
    review = ((item.get("geometry_stats") or {}).get("manual_review") or {})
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


def reviewed_table_mesh_exclusion_volume(
    item: dict[str, Any], center: np.ndarray, size: np.ndarray, yaw: float
) -> dict[str, Any]:
    bbox_min = np.asarray(item["bbox_min"], dtype=np.float64)
    bbox_max = np.asarray(item["bbox_max"], dtype=np.float64)
    return {
        "object_id": str(item.get("object_id") or ""),
        "center_xy_m": center[:2].astype(float).tolist(),
        "size_xy_m": (size[:2] + 0.12).astype(float).tolist(),
        "yaw_rad": float(yaw),
        # Preserve the floor while removing scanned legs and tabletop.
        "z_min_m": max(0.015, float(bbox_min[2]) - 0.02),
        "z_max_m": float(bbox_max[2]) + 0.08,
    }


def live_support_table_update_specs(
    support: dict[str, Any],
    reviewed: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build visual table updates from target-specific VLM/SAM2 geometry."""

    if support.get("schema_version") != "dream/support-surface/v1":
        raise ValueError("unsupported live support-surface schema")
    if support.get("frame_id") != "map":
        raise ValueError("live support surface must be expressed in map")
    if support.get("geometry_source") != "target_specific_vlm_sam2_rgbd":
        raise ValueError("live table updates require VLM/SAM2 RGB-D geometry")
    if support.get("target_specific") is not True:
        raise ValueError("live support surface is not target-specific")
    object_id = str(
        support.get("source_object_id") or support.get("surface_id") or ""
    )
    if object_id not in reviewed:
        raise ValueError(f"live support target is not reviewed: {object_id!r}")
    prior = reviewed[object_id]
    center = np.asarray(support.get("center_xy_m"), dtype=np.float64)
    size = np.asarray(support.get("size_xy_m"), dtype=np.float64)
    top_z = float(support.get("surface_z_m"))
    if (
        center.shape != (2,)
        or size.shape != (2,)
        or not np.isfinite(center).all()
        or not np.isfinite(size).all()
        or np.any(size <= 0.0)
        or not math.isfinite(top_z)
        or not 0.25 <= top_z <= 1.40
    ):
        raise ValueError("live support table geometry is invalid")
    if prior["kind"] == "round":
        radius = float(support.get("radius_m") or 0.5 * max(size))
        old_radius = float(prior["radius_m"])
        old_top_z = float(prior["top_z_m"])
        top_thickness = 0.055
        base_thickness = min(0.045, old_top_z * 0.08)
        old_stem_height = old_top_z - top_thickness - base_thickness
        new_base_thickness = min(0.045, top_z * 0.08)
        new_stem_height = max(0.05, top_z - top_thickness - new_base_thickness)
        prefix = str(prior["name_prefix"])
        return [
            {
                "name": f"{prefix}_top",
                "position": [center[0], center[1], top_z - top_thickness * 0.5],
                "scale": [radius / old_radius, radius / old_radius, 1.0],
            },
            {
                "name": f"{prefix}_stem",
                "position": [
                    center[0],
                    center[1],
                    new_base_thickness + new_stem_height * 0.5,
                ],
                "scale": [1.0, 1.0, new_stem_height / old_stem_height],
            },
            {
                "name": f"{prefix}_base",
                "position": [
                    center[0],
                    center[1],
                    new_base_thickness * 0.5,
                ],
                "scale": [radius / old_radius, radius / old_radius, 1.0],
            },
        ]
    prior_size = np.asarray(prior["size_m"], dtype=np.float64)
    observed_size = np.asarray(
        [size[0], size[1], max(0.20, top_z)], dtype=np.float64
    )
    yaw = float(prior.get("yaw_rad") or 0.0)
    return [
        {
            "name": "g1_twin_table_visual",
            "position": [center[0], center[1], top_z - observed_size[2] * 0.5],
            "orientation": [
                0.0,
                0.0,
                math.sin(yaw * 0.5),
                math.cos(yaw * 0.5),
            ],
            "scale": (observed_size / prior_size).astype(float).tolist(),
        }
    ]


def apply_live_support_table_updates(
    updates: list[dict[str, Any]],
    objects_by_name: dict[str, Any],
    tensor_module: Any,
) -> None:
    """Apply object-wrapper updates without nesting USD edit contexts.

    OmniGibson's scale and pose setters open their own ``editing_usd``
    contexts. An outer context rejects the whole live table update, leaving
    the reviewed tabletop at its old height while object tracking uses the new
    RGB-D support height.
    """

    for update in updates:
        visual = objects_by_name[update["name"]]
        if update.get("scale") is not None:
            visual.scale = tensor_module.tensor(
                update["scale"], dtype=tensor_module.float32
            )
        visual.set_position_orientation(
            position=tensor_module.tensor(
                update["position"], dtype=tensor_module.float32
            ),
            orientation=tensor_module.tensor(
                update.get("orientation", [0.0, 0.0, 0.0, 1.0]),
                dtype=tensor_module.float32,
            ),
            frame="world",
        )


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def quaternion_matrix_xyzw(value: Sequence[float]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(value, dtype=np.float64)).as_matrix()
    return matrix


def root_matrix(position: Sequence[float], quaternion_xyzw: Sequence[float]) -> np.ndarray:
    result = quaternion_matrix_xyzw(quaternion_xyzw)
    result[:3, 3] = np.asarray(position, dtype=np.float64)
    return result


def matrix_pose_xyzw(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation

    return matrix[:3, 3].astype(np.float32), Rotation.from_matrix(matrix[:3, :3]).as_quat().astype(np.float32)


def bounded_display_pose_step(
    previous: np.ndarray,
    target: np.ndarray,
    *,
    delta_sec: float,
    maximum_linear_speed_mps: float,
    maximum_angular_speed_deg_s: float,
) -> tuple[np.ndarray, bool]:
    """Move a presentation pose toward a measurement without teleporting."""

    from scipy.spatial.transform import Rotation

    before = np.asarray(previous, dtype=np.float64)
    desired = np.asarray(target, dtype=np.float64)
    dt = max(1.0e-3, min(float(delta_sec), 0.25))
    result = desired.copy()
    limited = False
    translation = desired[:3, 3] - before[:3, 3]
    distance = float(np.linalg.norm(translation))
    maximum_step = float(maximum_linear_speed_mps) * dt
    if distance > maximum_step > 0.0:
        result[:3, 3] = before[:3, 3] + translation * (maximum_step / distance)
        limited = True
    relative = before[:3, :3].T @ desired[:3, :3]
    rotation_vector = Rotation.from_matrix(relative).as_rotvec()
    angle = float(np.linalg.norm(rotation_vector))
    maximum_angle = math.radians(float(maximum_angular_speed_deg_s)) * dt
    if angle > maximum_angle > 0.0:
        result[:3, :3] = before[:3, :3] @ Rotation.from_rotvec(
            rotation_vector * (maximum_angle / angle)
        ).as_matrix()
        limited = True
    return result, limited


def fabric_world_matrix(gf: Any, pose_xyzw: np.ndarray) -> Any:
    """Convert PhysX [xyz, xyzw] into a row-vector USDRT Gf.Matrix4d."""

    rotation = quaternion_matrix_xyzw(pose_xyzw[3:7])[:3, :3]
    x, y, z = (float(value) for value in pose_xyzw[:3])
    return gf.Matrix4d(
        float(rotation[0, 0]), float(rotation[1, 0]), float(rotation[2, 0]), 0.0,
        float(rotation[0, 1]), float(rotation[1, 1]), float(rotation[2, 1]), 0.0,
        float(rotation[0, 2]), float(rotation[1, 2]), float(rotation[2, 2]), 0.0,
        x, y, z, 1.0,
    )


def odom_pose(packet: dict[str, Any]) -> tuple[np.ndarray, int, str] | None:
    pose = packet.get("pose") or {}
    position = pose.get("position") or {}
    orientation = pose.get("orientation") or {}
    try:
        matrix = root_matrix(
            [position[axis] for axis in ("x", "y", "z")],
            [orientation[axis] for axis in ("x", "y", "z", "w")],
        )
    except (KeyError, TypeError, ValueError):
        return None
    stamp = packet.get("stamp") or {}
    stamp_ns = int(stamp.get("sec", 0)) * 1_000_000_000 + int(stamp.get("nanosec", 0))
    return matrix, stamp_ns, str(packet.get("frame_id") or "unspecified_odom_frame")


def select_hand_link(body_names: Sequence[str], side: str) -> str:
    candidates = (
        f"{side}_hand_palm_link",
        f"{side}_hand_base_link",
        f"{side}_wrist_yaw_link",
        f"{side}_hand_index_0_link",
    )
    for candidate in candidates:
        if candidate in body_names:
            return candidate
    matches = [name for name in body_names if side in name and ("hand" in name or "wrist" in name)]
    if not matches:
        raise ValueError(f"no {side} hand/wrist link found in official G1 USD")
    return matches[0]


def select_foot_link(body_names: Sequence[str], side: str) -> str:
    candidates = (
        f"{side}_ankle_roll_link",
        f"{side}_foot_link",
        f"{side}_ankle_pitch_link",
    )
    for candidate in candidates:
        if candidate in body_names:
            return candidate
    matches = [name for name in body_names if side in name and ("foot" in name or "ankle" in name)]
    if not matches:
        raise ValueError(f"no {side} foot/ankle link found in official G1 USD")
    return matches[0]


def look_at_quat_opengl(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack((right, up, -forward))
    return Rotation.from_matrix(rotation).as_quat().astype(np.float32)


def set_usd_point_cloud(
    stage: Any,
    prim_path: str,
    points_m: np.ndarray,
    colors_rgb: np.ndarray,
    point_size_m: float,
) -> None:
    """Create or replace a visual-only UsdGeom.Points cloud."""

    from pxr import Sdf, UsdGeom, Vt

    points = np.ascontiguousarray(points_m, dtype=np.float32)
    colors = np.ascontiguousarray(colors_rgb, dtype=np.float32) / 255.0
    cloud = UsdGeom.Points.Define(stage, prim_path)
    cloud.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    cloud.GetWidthsAttr().Set(Vt.FloatArray([float(point_size_m)]))
    cloud.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    color_primvar = UsdGeom.PrimvarsAPI(cloud).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
    )
    color_primvar.Set(Vt.Vec3fArray.FromNumpy(colors))
    if len(points):
        bounds = np.stack((points.min(axis=0), points.max(axis=0))).astype(np.float32)
        cloud.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
    cloud.GetPrim().SetDocumentation("DREAM map evidence: visual only, no collision ownership")


def set_usd_triangle_mesh(
    stage: Any,
    prim_path: str,
    vertices_m: np.ndarray,
    triangles: np.ndarray,
    colors_rgba: np.ndarray,
) -> None:
    """Create a visual-only triangle mesh, used to seed reviewed incremental runs."""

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
    color_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
    )
    color_primvar.Set(Vt.Vec3fArray.FromNumpy(colors))
    if len(vertices):
        bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0))).astype(np.float32)
        mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
    mesh.GetPrim().SetDocumentation(
        "Reviewed prior-session nvblox mesh: visual only, no collision ownership"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, default=DEFAULT_G1_USD)
    parser.add_argument("--state-subscribe-endpoint", default="tcp://192.168.0.240:56030")
    parser.add_argument("--fk-bind-endpoint", default="tcp://127.0.0.1:56031")
    parser.add_argument("--sim-map-calibration", required=True, type=Path)
    parser.add_argument("--allow-diagnostic-calibration", action="store_true")
    parser.add_argument(
        "--map-reference-alignment",
        type=Path,
        help="Optional surveyed map_T_odom (or other root reference-frame) JSON.",
    )
    parser.add_argument(
        "--allow-diagnostic-map-reference-alignment",
        action="store_true",
        help="Simulation diagnostics only; formal runs require readiness=surveyed.",
    )
    parser.add_argument(
        "--diagnostic-root-z-offset-m",
        type=float,
        default=0.0,
        help="Temporary sim-frame Z correction for diagnostic calibration only; recorded in every report.",
    )
    parser.add_argument("--odom-udp-bind", default="0.0.0.0")
    parser.add_argument("--odom-udp-port", type=int, default=0, help="Existing g1_odom_udp_sender port; 0 disables.")
    parser.add_argument("--odom-max-age-sec", type=float, default=0.5)
    parser.add_argument(
        "--maximum-link-origin-floor-penetration-m",
        type=float,
        default=0.05,
        help=(
            "Fail the simulator report if map-authoritative G1 link origins "
            "penetrate below the map floor by more than this tolerance."
        ),
    )
    parser.add_argument("--include-legs", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--viewer-width", type=int, default=960)
    parser.add_argument("--viewer-height", type=int, default=720)
    parser.add_argument("--viewer-render-hz", type=float, default=15.0)
    parser.add_argument("--viewer-camera-position-m", type=float, nargs=3, default=(2.4, -2.4, 1.8))
    parser.add_argument("--viewer-camera-target-m", type=float, nargs=3, default=(0.0, 0.0, 0.7))
    parser.add_argument(
        "--diagnostic-root-presentation-yaw-offset-deg",
        type=float,
        default=0.0,
        help=(
            "Visual-only local yaw correction for a stationary diagnostic "
            "base frame. It never changes RGB-D, object, odometry or map poses."
        ),
    )
    parser.add_argument(
        "--diagnostic-anchor-root-yaw-to-first-sample",
        action="store_true",
        help=(
            "For a stationary base-local demo, remove the arbitrary IMU boot "
            "heading while retaining subsequent relative root orientation."
        ),
    )
    parser.add_argument(
        "--diagnostic-anchor-root-planar-to-first-sample",
        action="store_true",
        help=(
            "For a run-local demo, remove first-sample X/Y/yaw while "
            "preserving subsequent relative motion and measured Z/tilt."
        ),
    )
    parser.add_argument(
        "--fixed-viewer-camera",
        action="store_true",
        help="Keep the configured scene camera instead of following the first G1 root pose.",
    )
    parser.add_argument(
        "--viewer-operation-switch-g1-seq",
        type=int,
        default=-1,
        help="Switch a fixed overview camera to the operation view at this G1 sequence; -1 disables.",
    )
    parser.add_argument(
        "--viewer-operation-camera-position-m",
        type=float,
        nargs=3,
        default=(1.8, -1.9, 1.70),
    )
    parser.add_argument(
        "--viewer-operation-camera-target-m",
        type=float,
        nargs=3,
        default=(0.0, 0.04, 0.78),
    )
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--idle-timeout-sec", type=float, default=30.0)
    parser.add_argument(
        "--object-estimate-subscribe-endpoint",
        default="",
        help="Optional Coke-can FoundationPose/ObjectTwinState estimate stream.",
    )
    parser.add_argument(
        "--allow-empty-object-stream",
        action="store_true",
        help=(
            "Operational mapping mode: an enabled object endpoint may remain "
            "empty when no configured target is observed. Any received but "
            "rejected estimate still fails closed."
        ),
    )
    parser.add_argument(
        "--object-asset-registry",
        type=Path,
        default=ROOT / "configs/twin/assets.coke_can_demo.json",
    )
    parser.add_argument("--object-pool-size", type=int, default=3)
    parser.add_argument(
        "--object-interpolation-delay-ms",
        type=float,
        default=50.0,
        help=(
            "Receive-clock delay used for bounded SE(3) display interpolation. "
            "This changes render smoothness, never the reported estimator rate."
        ),
    )
    parser.add_argument(
        "--disable-object-interpolation",
        action="store_true",
        help="Apply every accepted object estimate immediately without display interpolation.",
    )
    parser.add_argument(
        "--object-display-max-linear-speed-mps", type=float, default=0.0
    )
    parser.add_argument(
        "--object-display-max-angular-speed-deg-s", type=float, default=0.0
    )
    parser.add_argument(
        "--accept-diagnostic-world-frame-as-sim",
        action="store_true",
        help="Simulation tests only; never use this for uncalibrated real G1 data.",
    )
    parser.add_argument(
        "--map-pointcloud",
        type=Path,
        help="Pre-built .pcd/.npz map evidence rendered without collision.",
    )
    parser.add_argument(
        "--reviewed-map-mesh",
        type=Path,
        help=(
            "Reviewed final nvblox .npz with vertices/triangles/colors. It is shown "
            "as visual-only map-frame context while the new live mesh grows."
        ),
    )
    parser.add_argument(
        "--reviewed-scene-objects",
        type=Path,
        help=(
            "Reviewed scene_objects.json. Coarse objects are visual bbox cubes; "
            "the largest reviewed table uses the B1K square-table asset."
        ),
    )
    parser.add_argument(
        "--live-support-surface",
        type=Path,
        help=(
            "Target-specific VLM/SAM2 RGB-D support surface used to update "
            "the corresponding visual table after fine inspection."
        ),
    )
    parser.add_argument(
        "--exclude-reviewed-table-mesh",
        action="store_true",
        help=(
            "Hide reviewed/live nvblox triangles inside table replacement "
            "volumes so clean table assets do not overlap scanned geometry."
        ),
    )
    parser.add_argument("--map-pointcloud-voxel-m", type=float, default=0.08)
    parser.add_argument("--map-pointcloud-max-points", type=int, default=250_000)
    parser.add_argument("--map-pointcloud-min-xyz-m", type=float, nargs=3)
    parser.add_argument("--map-pointcloud-max-xyz-m", type=float, nargs=3)
    parser.add_argument("--map-pointcloud-point-size-m", type=float, default=0.035)
    parser.add_argument(
        "--map-pointcloud-z-offset-m",
        type=float,
        default=0.0,
        help="Diagnostic-only visual Z correction; forbidden with surveyed calibration.",
    )
    parser.add_argument(
        "--scene-evidence-subscribe-endpoint",
        default="",
        help="Optional conflated incremental map evidence stream in the map frame.",
    )
    parser.add_argument(
        "--nvblox-mesh-subscribe-endpoint",
        default="",
        help="Optional validated incremental nvblox Mesh stream in the map frame.",
    )
    parser.add_argument("--nvblox-maximum-blocks", type=int, default=100_000)
    parser.add_argument("--nvblox-maximum-vertices", type=int, default=10_000_000)
    parser.add_argument(
        "--nvblox-max-updates-per-loop",
        type=int,
        default=1,
        help="Bound visual mesh work so G1/object state cannot be head-of-line blocked.",
    )
    parser.add_argument(
        "--object-max-updates-per-loop",
        type=int,
        default=3,
        help="Bound object USD writes before the latest G1 state is applied.",
    )
    parser.add_argument(
        "--require-live-g1",
        action="store_true",
        help="Fail closed unless every consumed G1 state is from the read-only Unitree SDK relay.",
    )
    parser.add_argument(
        "--require-live-nvblox",
        action="store_true",
        help="Fail closed unless nvblox Mesh updates are sourced from live ROS.",
    )
    parser.add_argument("--add-table", action="store_true", help="Load a B1K breakfast table visual asset.")
    parser.add_argument("--add-table-proxy", action="store_true")
    parser.add_argument(
        "--add-round-table-demo",
        action="store_true",
        help="Add a visual-only white round pedestal table for a live RGB-D demo.",
    )
    parser.add_argument("--table-center-x-m", type=float, default=0.8)
    parser.add_argument("--table-center-y-m", type=float, default=0.0)
    parser.add_argument(
        "--table-center-z-m",
        type=float,
        help="Deprecated legacy cube centre; interpreted as tabletop top minus 5 cm.",
    )
    parser.add_argument("--table-top-z-m", type=float, default=0.74)
    parser.add_argument("--table-size-m", type=float, nargs=3, default=DEFAULT_TABLE_SIZE_M)
    parser.add_argument("--table-category", default=DEFAULT_TABLE_CATEGORY)
    parser.add_argument("--table-model", default=DEFAULT_TABLE_MODEL)
    parser.add_argument("--round-table-radius-m", type=float, default=0.45)
    parser.add_argument("--disable-table-collision-proxy", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.object_pool_size < 1 or args.object_pool_size > 32:
        parser.error("--object-pool-size must be within [1, 32]")
    if args.object_interpolation_delay_ms < 0.0 or args.object_interpolation_delay_ms > 500.0:
        parser.error("--object-interpolation-delay-ms must be within [0, 500]")
    display_limits = (
        args.object_display_max_linear_speed_mps,
        args.object_display_max_angular_speed_deg_s,
    )
    if any(value < 0.0 for value in display_limits) or (
        (display_limits[0] == 0.0) != (display_limits[1] == 0.0)
    ):
        parser.error("object display speed limits must both be zero or both be positive")
    if not math.isfinite(args.diagnostic_root_presentation_yaw_offset_deg):
        parser.error("--diagnostic-root-presentation-yaw-offset-deg must be finite")
    if args.map_pointcloud_max_points < 1:
        parser.error("--map-pointcloud-max-points must be positive")
    if args.map_pointcloud_point_size_m <= 0.0:
        parser.error("--map-pointcloud-point-size-m must be positive")
    if args.nvblox_maximum_blocks < 1 or args.nvblox_maximum_vertices < 1:
        parser.error("nvblox block and vertex limits must be positive")
    if args.nvblox_max_updates_per_loop < 1 or args.object_max_updates_per_loop < 1:
        parser.error("nvblox/object per-loop update budgets must be positive")
    if not 0.0 <= args.maximum_link_origin_floor_penetration_m <= 0.20:
        parser.error(
            "--maximum-link-origin-floor-penetration-m must remain within [0, 0.20]"
        )
    if args.table_center_z_m is not None:
        args.table_top_z_m = args.table_center_z_m + 0.05
    if args.round_table_radius_m <= 0.0:
        parser.error("--round-table-radius-m must be positive")
    return args


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after accepting the NVIDIA EULA")
    usd_path = args.usd.expanduser().resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(f"G1 USD not found: {usd_path}")
    calibration_path = args.sim_map_calibration.expanduser().resolve()
    calibration_payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    live_map_session = (
        LiveMapSessionContract.from_dict(calibration_payload)
        if calibration_payload.get("schema_version")
        == LIVE_MAP_SESSION_SCHEMA_VERSION
        else None
    )
    calibration = SimMapCalibration.load(calibration_path)
    production_calibration = calibration.readiness in {
        "surveyed",
        "identity_by_construction",
    }
    if (
        abs(args.diagnostic_root_presentation_yaw_offset_deg) > 1.0e-9
        and not args.allow_diagnostic_calibration
    ):
        raise ValueError(
            "diagnostic root presentation yaw requires --allow-diagnostic-calibration"
        )
    if args.diagnostic_anchor_root_yaw_to_first_sample and (
        not args.allow_diagnostic_calibration or live_map_session is not None
    ):
        raise ValueError(
            "diagnostic root yaw anchoring requires diagnostic calibration "
            "without a live map-session contract"
        )
    if (
        args.diagnostic_anchor_root_planar_to_first_sample
        and (
            not args.allow_diagnostic_calibration
            or live_map_session is not None
        )
    ):
        raise ValueError(
            "diagnostic planar root anchoring requires diagnostic calibration "
            "without a live map-session contract"
        )
    if (
        args.diagnostic_anchor_root_yaw_to_first_sample
        and args.diagnostic_anchor_root_planar_to_first_sample
    ):
        raise ValueError("choose yaw-only or planar first-sample root anchoring")
    if not production_calibration and not args.allow_diagnostic_calibration:
        raise ValueError(
            "diagnostic sim-map calibration rejected; pass a surveyed calibration "
            "or a live identity-by-construction session contract"
        )
    if not np.isfinite(args.diagnostic_root_z_offset_m) or abs(args.diagnostic_root_z_offset_m) > 1.0:
        raise ValueError("diagnostic root Z offset must be finite and within [-1, 1] metre")
    if production_calibration and args.diagnostic_root_z_offset_m != 0.0:
        raise ValueError("diagnostic root Z offset is forbidden with production sim-map alignment")
    if not np.isfinite(args.map_pointcloud_z_offset_m) or abs(args.map_pointcloud_z_offset_m) > 2.0:
        raise ValueError("map point-cloud Z offset must be finite and within [-2, 2] metres")
    if production_calibration and args.map_pointcloud_z_offset_m != 0.0:
        raise ValueError("map point-cloud Z offset is forbidden with production sim-map alignment")
    map_reference_alignment: MapReferenceAlignment | None = None
    if args.map_reference_alignment is not None:
        map_reference_alignment = MapReferenceAlignment.load(
            args.map_reference_alignment.expanduser().resolve()
        )
        if (
            map_reference_alignment.readiness != "surveyed"
            and not args.allow_diagnostic_map_reference_alignment
        ):
            raise ValueError(
                "diagnostic map-reference alignment rejected; "
                "provide a surveyed alignment"
            )
    object_asset = None
    object_pool_ids = tuple(
        f"coke_pool_{index:03d}" for index in range(1, args.object_pool_size + 1)
    )
    scene_objects: list[dict[str, Any]] = []
    reviewed_active_objects: list[dict[str, Any]] = []
    reviewed_table_pose: dict[str, Any] | None = None
    reviewed_asset_table_id: str | None = None
    reviewed_round_table_ids: list[str] = []
    reviewed_table_runtime_geometry: dict[str, dict[str, Any]] = {}
    reviewed_table_mesh_exclusion_volumes: list[dict[str, Any]] = []
    if args.reviewed_scene_objects is not None:
        reviewed_objects_path = args.reviewed_scene_objects.expanduser().resolve()
        if not reviewed_objects_path.is_file():
            raise FileNotFoundError(
                f"reviewed scene objects not found: {reviewed_objects_path}"
            )
        reviewed_payload = json.loads(
            reviewed_objects_path.read_text(encoding="utf-8")
        )
        reviewed_records = (
            reviewed_payload.get("objects", reviewed_payload)
            if isinstance(reviewed_payload, dict)
            else reviewed_payload
        )
        reviewed_active_objects = [
            item
            for item in reviewed_records
            if isinstance(item, dict) and item.get("state", "active") == "active"
        ]
        reviewed_tables = [
            item
            for item in reviewed_active_objects
            if str(item.get("class_name")) == "table"
        ]
        reviewed_asset_table = (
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
        reviewed_asset_table_id = (
            None
            if reviewed_asset_table is None
            else str(reviewed_asset_table["object_id"])
        )
        for item in reviewed_active_objects:
            bbox_min = np.asarray(item["bbox_min"], dtype=np.float64)
            bbox_max = np.asarray(item["bbox_max"], dtype=np.float64)
            center, size, yaw = reviewed_object_geometry(item)
            object_id = str(item["object_id"])
            if object_id == reviewed_asset_table_id:
                geometry = item.get("geometry_stats") or {}
                top_z = float(geometry.get("support_surface_z", bbox_max[2]))
                scene_objects.extend(
                    table_scene_object_configs(
                        center_xy_m=center[:2],
                        top_z_m=top_z,
                        size_m=size,
                        include_collision_proxy=False,
                    )
                )
                reviewed_table_pose = {
                    "center_xy_m": center[:2].astype(float).tolist(),
                    "top_z_m": top_z,
                    "size_m": size.astype(float).tolist(),
                    "yaw_rad": yaw,
                }
                reviewed_table_runtime_geometry[object_id] = {
                    "kind": "dataset",
                    **reviewed_table_pose,
                }
                reviewed_table_mesh_exclusion_volumes.append(
                    reviewed_table_mesh_exclusion_volume(
                        item, center, size, yaw
                    )
                )
                continue
            if object_id == "table_2" and str(item.get("class_name")) == "table":
                geometry = item.get("geometry_stats") or {}
                top_z = float(geometry.get("support_surface_z", bbox_max[2]))
                scene_objects.extend(
                    round_table_scene_object_configs(
                        center_xy_m=center[:2],
                        top_z_m=top_z,
                        radius_m=float(np.max(size[:2]) * 0.5),
                        name_prefix=(
                            f"reviewed_{safe_prim_name(object_id)}_round"
                        ),
                    )
                )
                reviewed_round_table_ids.append(object_id)
                reviewed_table_runtime_geometry[object_id] = {
                    "kind": "round",
                    "center_xy_m": center[:2].astype(float).tolist(),
                    "top_z_m": top_z,
                    "radius_m": float(np.max(size[:2]) * 0.5),
                    "name_prefix": f"reviewed_{safe_prim_name(object_id)}_round",
                }
                reviewed_table_mesh_exclusion_volumes.append(
                    reviewed_table_mesh_exclusion_volume(
                        item, center, size, yaw
                    )
                )
                continue
            scene_objects.append(
                {
                    "type": "PrimitiveObject",
                    "name": f"reviewed_{safe_prim_name(str(item['object_id']))}",
                    "category": "reviewed_coarse_bbox",
                    "primitive_type": "Cube",
                    "scale": size.astype(float).tolist(),
                    "rgba": REVIEWED_CLASS_COLORS.get(
                        str(item.get("class_name")), [0.7, 0.7, 0.7, 0.25]
                    ),
                    "visible": True,
                    "fixed_base": True,
                    "visual_only": True,
                    "include_default_states": False,
                    "position": center.astype(float).tolist(),
                    "orientation": [
                        0.0,
                        0.0,
                        math.sin(yaw * 0.5),
                        math.cos(yaw * 0.5),
                    ],
                }
            )
    if args.object_estimate_subscribe_endpoint:
        object_asset = AssetRegistry.load(args.object_asset_registry).get("coke_can_v1")
        object_asset.require_production_ready()
        assert object_asset.visual_usd is not None
        scene_objects.extend(
            coke_can_object_configs(
                object_pool_ids,
                object_asset.visual_usd,
                include_table=False,
            )
        )
    legacy_table_enabled = bool(args.add_table or args.add_table_proxy)
    round_table_enabled = bool(args.add_round_table_demo)
    if legacy_table_enabled and round_table_enabled:
        raise ValueError("legacy and round demo tables are mutually exclusive")
    table_enabled = bool(legacy_table_enabled or round_table_enabled)
    if table_enabled and reviewed_table_pose is not None:
        raise ValueError(
            "legacy --add-table cannot be combined with --reviewed-scene-objects"
        )
    if legacy_table_enabled:
        scene_objects.extend(
            table_scene_object_configs(
                center_xy_m=(args.table_center_x_m, args.table_center_y_m),
                top_z_m=args.table_top_z_m,
                size_m=args.table_size_m,
                category=args.table_category,
                model=args.table_model,
                include_collision_proxy=not args.disable_table_collision_proxy,
            )
        )
    elif round_table_enabled:
        scene_objects.extend(
            round_table_scene_object_configs(
                center_xy_m=(args.table_center_x_m, args.table_center_y_m),
                top_z_m=args.table_top_z_m,
                radius_m=args.round_table_radius_m,
            )
        )
    static_map_evidence = None
    if args.map_pointcloud is not None:
        static_map_evidence = load_point_cloud_evidence(
            args.map_pointcloud,
            voxel_size_m=args.map_pointcloud_voxel_m,
            maximum_points=args.map_pointcloud_max_points,
            minimum_xyz_m=args.map_pointcloud_min_xyz_m,
            maximum_xyz_m=args.map_pointcloud_max_xyz_m,
            transform=calibration.sim_T_map,
            z_offset_m=args.map_pointcloud_z_offset_m,
        )
    reviewed_map_mesh: dict[str, np.ndarray] | None = None
    reviewed_mesh_triangles_removed = 0
    if args.reviewed_map_mesh is not None:
        reviewed_mesh_path = args.reviewed_map_mesh.expanduser().resolve()
        if not reviewed_mesh_path.is_file():
            raise FileNotFoundError(f"reviewed map mesh not found: {reviewed_mesh_path}")
        with np.load(reviewed_mesh_path) as data:
            reviewed_vertices = np.asarray(data["vertices"], dtype=np.float32).reshape((-1, 3))
            reviewed_triangles = np.asarray(data["triangles"], dtype=np.int32).reshape((-1, 3))
            reviewed_colors = np.asarray(data["colors"], dtype=np.uint8)
        if reviewed_colors.shape != (reviewed_vertices.shape[0], 4):
            raise ValueError("reviewed map mesh colors must be one RGBA value per vertex")
        if reviewed_triangles.size and (
            int(reviewed_triangles.min()) < 0
            or int(reviewed_triangles.max()) >= reviewed_vertices.shape[0]
        ):
            raise ValueError("reviewed map mesh triangle index is out of range")
        if (
            args.exclude_reviewed_table_mesh
            and reviewed_table_mesh_exclusion_volumes
            and len(reviewed_triangles)
        ):
            triangle_centroids = reviewed_vertices[reviewed_triangles].mean(
                axis=1
            )
            drop = points_inside_oriented_volumes(
                triangle_centroids,
                reviewed_table_mesh_exclusion_volumes,
            )
            reviewed_mesh_triangles_removed = int(np.count_nonzero(drop))
            reviewed_triangles = np.ascontiguousarray(
                reviewed_triangles[~drop], dtype=np.int32
            )
        reviewed_map_mesh = {
            "vertices": transform_cloud(reviewed_vertices, calibration.sim_T_map),
            "triangles": reviewed_triangles,
            "colors": reviewed_colors,
            "path": np.asarray([str(reviewed_mesh_path)], dtype=object),
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch as th
    import omnigibson as og
    from omnigibson.macros import gm

    gm.HEADLESS = bool(args.headless)
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    env = og.Environment(
        configs={
            "render": {"viewer_width": args.viewer_width, "viewer_height": args.viewer_height},
            "env": {"action_frequency": 30, "physics_frequency": 120},
            "scene": {"type": "Scene"},
            "robots": [],
            # Scene already creates /World/ground_plane at z=0. A second
            # cube floor obscured the G1 lower body in the viewer.
            "objects": scene_objects,
        }
    )
    try:
        import carb
        import omni.usd
        import usdrt
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.utils.stage import add_reference_to_stage
        from pxr import UsdPhysics

        settings = carb.settings.get_settings()
        settings.set("/rtx/rendermode", "RaytracedLighting")
        settings.set_int("/rtx/post/dlss/execMode", 0)
        settings.set_bool("/rtx/reflections/enabled", False)
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_bool("/rtx/flow/enabled", False)
        floor_prim_path = "/World/ground_plane"
        floor_top_z_m = 0.0
        pool_objects = (
            {
                object_id: next(obj for obj in env.scene.objects if obj.name == object_id)
                for object_id in object_pool_ids
            }
            if args.object_estimate_subscribe_endpoint
            else {}
        )
        for obj in pool_objects.values():
            obj.visible = False
        reference_path = "/World/G1Mirror"
        with og.sim.editing_usd():
            add_reference_to_stage(str(usd_path), reference_path)
        for _ in range(8):
            og.sim.step()
        stage = omni.usd.get_context().get_stage()
        table_visual = None
        if legacy_table_enabled:
            table_visual = next(
                obj for obj in env.scene.objects if obj.name == "g1_twin_table_visual"
            )
            table_visual.set_bbox_center_position_orientation(
                position=th.tensor(
                    table_bbox_center_m(
                        (args.table_center_x_m, args.table_center_y_m),
                        args.table_top_z_m,
                        args.table_size_m,
                    ),
                    dtype=th.float32,
                ),
                orientation=th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float32),
            )
        elif reviewed_table_pose is not None:
            table_visual = next(
                obj for obj in env.scene.objects if obj.name == "g1_twin_table_visual"
            )
            table_visual.set_bbox_center_position_orientation(
                position=th.tensor(
                    table_bbox_center_m(
                        reviewed_table_pose["center_xy_m"],
                        reviewed_table_pose["top_z_m"],
                        reviewed_table_pose["size_m"],
                    ),
                    dtype=th.float32,
                ),
                orientation=th.tensor(
                    [
                        0.0,
                        0.0,
                        math.sin(float(reviewed_table_pose["yaw_rad"]) * 0.5),
                        math.cos(float(reviewed_table_pose["yaw_rad"]) * 0.5),
                    ],
                    dtype=th.float32,
                ),
            )
        map_evidence_prim_path = "/World/MapEvidence/Points"
        nvblox_renderer = UsdMeshChunkRenderer("/World/NvbloxReconstruction")
        if reviewed_map_mesh is not None:
            with og.sim.editing_usd():
                set_usd_triangle_mesh(
                    stage,
                    "/World/ReviewedNvbloxMesh",
                    reviewed_map_mesh["vertices"],
                    reviewed_map_mesh["triangles"],
                    reviewed_map_mesh["colors"],
                )
        if static_map_evidence is not None:
            with og.sim.editing_usd():
                set_usd_point_cloud(
                    stage,
                    map_evidence_prim_path,
                    static_map_evidence.points_m,
                    static_map_evidence.colors_rgb,
                    args.map_pointcloud_point_size_m,
                )
        articulation_paths = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if str(prim.GetPath()).startswith(reference_path) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        if not articulation_paths:
            raise RuntimeError("official G1 USD contains no articulation root after import")
        articulation_path = sorted(articulation_paths, key=len)[0]
        robot = SingleArticulation(prim_path=articulation_path, name="g1_read_only_mirror", reset_xform_properties=False)
        robot.initialize()
        robot.disable_gravity()
        dof_names = tuple(robot.dof_names)
        body_names = tuple(robot._articulation_view.body_names)
        body_prim_paths = tuple(f"{reference_path}/{name}" for name in body_names)
        missing_body_prims = [path for path in body_prim_paths if not stage.GetPrimAtPath(path).IsValid()]
        if missing_body_prims:
            raise RuntimeError(f"official G1 USD body prims missing after import: {missing_body_prims}")
        left_link = select_hand_link(body_names, "left")
        right_link = select_hand_link(body_names, "right")
        left_foot_link = select_foot_link(body_names, "left")
        right_foot_link = select_foot_link(body_names, "right")
        left_link_index = robot._articulation_view.get_body_index(left_link)
        right_link_index = robot._articulation_view.get_body_index(right_link)
        left_foot_link_index = robot._articulation_view.get_body_index(left_foot_link)
        right_foot_link_index = robot._articulation_view.get_body_index(right_foot_link)
        if og.sim.viewer_camera is not None:
            camera_position = np.asarray(args.viewer_camera_position_m, dtype=np.float32)
            camera_target = np.asarray(args.viewer_camera_target_m, dtype=np.float32)
            og.sim.viewer_camera.set_position_orientation(
                position=th.tensor(camera_position),
                orientation=th.tensor(look_at_quat_opengl(camera_position, camera_target)),
                frame="world",
            )
        for _ in range(4):
            og.sim.render()

        context = zmq.Context()
        state_socket = context.socket(zmq.SUB)
        state_socket.setsockopt(zmq.SUBSCRIBE, b"")
        state_socket.setsockopt(zmq.RCVHWM, 2)
        state_socket.setsockopt(zmq.CONFLATE, 1)
        state_socket.setsockopt(zmq.LINGER, 0)
        state_socket.connect(args.state_subscribe_endpoint)
        fk_socket = context.socket(zmq.PUB)
        fk_socket.setsockopt(zmq.SNDHWM, 2)
        fk_socket.setsockopt(zmq.LINGER, 0)
        fk_socket.bind(args.fk_bind_endpoint)
        poller = zmq.Poller()
        poller.register(state_socket, zmq.POLLIN)
        scene_evidence_socket = None
        if args.scene_evidence_subscribe_endpoint:
            scene_evidence_socket = context.socket(zmq.SUB)
            scene_evidence_socket.setsockopt(zmq.SUBSCRIBE, b"")
            scene_evidence_socket.setsockopt(zmq.CONFLATE, 1)
            scene_evidence_socket.setsockopt(zmq.LINGER, 0)
            scene_evidence_socket.connect(args.scene_evidence_subscribe_endpoint)
            poller.register(scene_evidence_socket, zmq.POLLIN)
        nvblox_mesh_socket = None
        if args.nvblox_mesh_subscribe_endpoint:
            nvblox_mesh_socket = context.socket(zmq.SUB)
            nvblox_mesh_socket.setsockopt(zmq.SUBSCRIBE, b"")
            # Do not conflate incremental deltas. Periodic full snapshots from
            # the upstream bridge recover late joins or an occasional gap.
            nvblox_mesh_socket.setsockopt(zmq.RCVHWM, 100)
            nvblox_mesh_socket.setsockopt(zmq.LINGER, 0)
            nvblox_mesh_socket.connect(args.nvblox_mesh_subscribe_endpoint)
            poller.register(nvblox_mesh_socket, zmq.POLLIN)
        object_socket = None
        if args.object_estimate_subscribe_endpoint:
            object_socket = context.socket(zmq.SUB)
            object_socket.setsockopt(zmq.SUBSCRIBE, b"")
            object_socket.setsockopt(zmq.RCVHWM, 100)
            object_socket.setsockopt(zmq.LINGER, 0)
            object_socket.connect(args.object_estimate_subscribe_endpoint)
            poller.register(object_socket, zmq.POLLIN)
        odom_socket: socket.socket | None = None
        if args.odom_udp_port > 0:
            odom_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            odom_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            odom_socket.bind((args.odom_udp_bind, args.odom_udp_port))
            odom_socket.setblocking(False)
        print(
            json.dumps(
                {
                    "event": "g1_omnigibson_mirror_ready",
                    "articulation_path": articulation_path,
                    "dof_count": len(dof_names),
                    "body_count": len(body_names),
                    "left_fk_link": left_link,
                    "right_fk_link": right_link,
                    "left_foot_link": left_foot_link,
                    "right_foot_link": right_foot_link,
                    "state_endpoint": args.state_subscribe_endpoint,
                    "diagnostic_root_z_offset_m": args.diagnostic_root_z_offset_m,
                    "navigation_base_frame_id": (
                        None if live_map_session is None else live_map_session.base_frame_id
                    ),
                    "articulation_root_frame_id": (
                        None
                        if live_map_session is None
                        else live_map_session.articulation_root_frame_id
                    ),
                    "base_T_articulation_root": (
                        None
                        if live_map_session is None
                        else live_map_session.base_T_articulation_root.astype(float).tolist()
                    ),
                    "map_reference_alignment_id": (
                        None
                        if map_reference_alignment is None
                        else map_reference_alignment.alignment_id
                    ),
                    "floor_prim_path": floor_prim_path,
                    "floor_top_z_m": floor_top_z_m,
                    "viewer_link_transform_mode": "explicit_fabric_world_xform",
                    "object_estimate_endpoint": (
                        args.object_estimate_subscribe_endpoint or None
                    ),
                    "object_pool_size": len(pool_objects),
                    "object_asset_id": (
                        None if object_asset is None else object_asset.asset_id
                    ),
                    "map_evidence": (
                        None if static_map_evidence is None else static_map_evidence.summary()
                    ),
                    "reviewed_map_mesh": (
                        None
                        if reviewed_map_mesh is None
                        else {
                            "path": str(reviewed_map_mesh["path"][0]),
                            "vertices": int(reviewed_map_mesh["vertices"].shape[0]),
                            "triangles": int(reviewed_map_mesh["triangles"].shape[0]),
                            "prim_path": "/World/ReviewedNvbloxMesh",
                            "visual_only": True,
                        }
                    ),
                    "scene_evidence_endpoint": args.scene_evidence_subscribe_endpoint or None,
                    "nvblox_mesh_endpoint": args.nvblox_mesh_subscribe_endpoint or None,
                    "nvblox_collision_enabled": False,
                    "map_evidence_collision_enabled": False,
                    "table_enabled": table_enabled,
                    "table_asset": (
                        None
                        if not table_enabled
                        else (
                            {"type": "procedural_round_pedestal", "radius_m": args.round_table_radius_m}
                            if round_table_enabled
                            else {"category": args.table_category, "model": args.table_model}
                        )
                    ),
                    "table_collision_proxy_enabled": (
                        legacy_table_enabled and not args.disable_table_collision_proxy
                    ),
                    "reviewed_coarse_object_count": len(reviewed_active_objects),
                    "reviewed_coarse_rendering": (
                        None
                        if not reviewed_active_objects
                        else "bbox_cubes_except_square_table_1_and_round_table_2"
                    ),
                    "reviewed_largest_table_asset_object_id": reviewed_asset_table_id,
                    "reviewed_round_table_asset_object_ids": reviewed_round_table_ids,
                    "exclude_reviewed_table_mesh": bool(
                        args.exclude_reviewed_table_mesh
                    ),
                    "reviewed_mesh_triangles_removed": (
                        reviewed_mesh_triangles_removed
                    ),
                }
            ),
            flush=True,
        )

        stopped = {"value": False}

        def stop(_signum: int, _frame: Any) -> None:
            stopped["value"] = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        received = 0
        applied = 0
        rejected = 0
        drained = 0
        missing_left = 0
        missing_right = 0
        live_states = 0
        mock_states = 0
        source_counts: Counter[str] = Counter()
        selected_joint_count_counts: Counter[int] = Counter()
        root_source_counts: Counter[str] = Counter()
        root_reference_frame_counts: Counter[str] = Counter()
        root_transform_rule_counts: Counter[str] = Counter()
        apply_ms: list[float] = []
        host_receive_to_apply_ms: list[float] = []
        joint_readback_error_rad: list[float] = []
        fabric_link_write_ms: list[float] = []
        fabric_link_translation_error_m: list[float] = []
        fabric_link_rotation_error_rad: list[float] = []
        left_foot_link_z_m: list[float] = []
        right_foot_link_z_m: list[float] = []
        minimum_link_origin_z_m: list[float] = []
        map_root_minimum_link_origin_z_m: list[float] = []
        articulation_root_transform_applied = 0
        diagnostic_root_initial_yaw_rad: float | None = None
        diagnostic_root_planar_anchor: np.ndarray | None = None
        startup_states_waiting_for_navigation_pose = 0
        render_ms: list[float] = []
        object_received = 0
        object_applied = 0
        object_rejected = 0
        object_slot_by_id: dict[str, str] = {}
        object_apply_ms: list[float] = []
        object_estimate_to_apply_ms: list[float] = []
        object_display_write_ms: list[float] = []
        object_display_pose_writes = 0
        object_display_samples = 0
        object_display_modes: Counter[str] = Counter()
        object_pose_buffers = MultiObjectPoseInterpolator(maximum_samples=4)
        object_finished_ns_by_seq: dict[str, dict[int, int]] = {}
        last_latency_source_seq: dict[str, int] = {}
        last_display_matrix: dict[str, np.ndarray] = {}
        last_display_time_sec: dict[str, float] = {}
        object_transform_rules: Counter[str] = Counter()
        object_tracking_states: Counter[str] = Counter()
        object_parent_transitions: list[dict[str, Any]] = []
        latest_object_parent: dict[str, tuple[str | None, str | None]] = {}
        latest_object_tracking: dict[str, str] = {}
        latest_object_source_seq: dict[str, int] = {}
        scene_evidence_received = 0
        scene_evidence_applied = 0
        scene_evidence_rejected = 0
        scene_evidence_point_counts: list[float] = []
        scene_evidence_apply_ms: list[float] = []
        latest_scene_evidence_metadata: dict[str, Any] | None = None
        nvblox_received = 0
        nvblox_applied = 0
        nvblox_rejected = 0
        nvblox_apply_ms: list[float] = []
        nvblox_bridge_to_apply_ms: list[float] = []
        nvblox_block_counts: list[float] = []
        nvblox_vertex_counts: list[float] = []
        nvblox_written_blocks = 0
        nvblox_skipped_identical_blocks = 0
        nvblox_table_triangles_removed = 0
        nvblox_deferred_cycles = 0
        object_deferred_cycles = 0
        live_support_updates_applied = 0
        live_support_updates_rejected = 0
        live_support_last_mtime_ns: int | None = None
        latest_live_support_surface: dict[str, Any] | None = None
        live_support_path = (
            None
            if args.live_support_surface is None
            else args.live_support_surface.expanduser().resolve()
        )
        main_loop_cycles = 0
        latest_nvblox_metadata: dict[str, Any] | None = None
        last_odom: tuple[np.ndarray, int, int, str] | None = None
        viewer_camera_centered = False
        viewer_operation_camera_switched = False
        viewer_operation_camera_switch_seq: int | None = None
        started = time.monotonic()
        last_state_at = started
        next_render = started
        ack_path = args.output_dir / "fk_states.jsonl"
        error_path = args.output_dir / "errors.jsonl"
        object_path = args.output_dir / "object_states.jsonl"
        runtime_status_path = args.output_dir / "runtime_status.json"
        live_support_audit_path = args.output_dir / "live_support_updates.jsonl"
        with ack_path.open("x", encoding="utf-8") as ack_stream, error_path.open(
            "x", encoding="utf-8"
        ) as error_stream, object_path.open("x", encoding="utf-8") as object_stream:
            while not stopped["value"]:
                main_loop_cycles += 1
                now = time.monotonic()
                if args.duration_sec > 0 and now - started >= args.duration_sec:
                    break
                if applied > 0 and now - last_state_at >= args.idle_timeout_sec:
                    break
                if live_support_path is not None and live_support_path.is_file():
                    current_mtime_ns = live_support_path.stat().st_mtime_ns
                    if current_mtime_ns != live_support_last_mtime_ns:
                        try:
                            support_value = json.loads(
                                live_support_path.read_text(encoding="utf-8")
                            )
                            updates = live_support_table_update_specs(
                                support_value, reviewed_table_runtime_geometry
                            )
                            by_name = {obj.name: obj for obj in env.scene.objects}
                            apply_live_support_table_updates(updates, by_name, th)
                            latest_live_support_surface = support_value
                            live_support_last_mtime_ns = current_mtime_ns
                            live_support_updates_applied += 1
                            with live_support_audit_path.open(
                                "a", encoding="utf-8"
                            ) as stream:
                                stream.write(
                                    json.dumps(
                                        {
                                            "status": "APPLIED",
                                            "stamp_ns": time.time_ns(),
                                            "support_surface": support_value,
                                            "updates": updates,
                                        },
                                        sort_keys=True,
                                    )
                                    + "\n"
                                )
                        except Exception as exc:
                            live_support_last_mtime_ns = current_mtime_ns
                            live_support_updates_rejected += 1
                            error_stream.write(
                                json.dumps(
                                    {
                                        "message_type": (
                                            "LIVE_SUPPORT_SURFACE_REJECTED"
                                        ),
                                        "error_type": type(exc).__name__,
                                        "error": str(exc),
                                        "stamp_ns": time.time_ns(),
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                            error_stream.flush()
                if odom_socket is not None:
                    while True:
                        try:
                            packet, _address = odom_socket.recvfrom(65535)
                        except BlockingIOError:
                            break
                        decoded = odom_pose(json.loads(packet.decode("utf-8")))
                        if decoded is not None:
                            last_odom = (decoded[0], decoded[1], time.time_ns(), decoded[2])
                ready = dict(poller.poll(timeout=0))
                if nvblox_mesh_socket is not None and nvblox_mesh_socket in ready:
                    # G1 and object state are the real-time foreground. Mesh is
                    # visual background work and is intentionally deferred for
                    # one loop when either foreground stream is ready.
                    foreground_ready = state_socket in ready or (
                        object_socket is not None and object_socket in ready
                    )
                    mesh_budget = 0 if foreground_ready else args.nvblox_max_updates_per_loop
                    if foreground_ready:
                        nvblox_deferred_cycles += 1
                    for _mesh_number in range(mesh_budget):
                        try:
                            frames = nvblox_mesh_socket.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        nvblox_received += 1
                        mesh_apply_started = time.perf_counter_ns()
                        try:
                            mesh_update = decode_mesh_update(
                                frames,
                                maximum_blocks=args.nvblox_maximum_blocks,
                                maximum_vertices=args.nvblox_maximum_vertices,
                            )
                            if args.require_live_nvblox:
                                require_live_source(
                                    mesh_update.source,
                                    allowed={"live_ros"},
                                )
                            if (
                                args.exclude_reviewed_table_mesh
                                and reviewed_table_mesh_exclusion_volumes
                            ):
                                mesh_update, removed_triangles = (
                                    filter_mesh_update_oriented_volumes(
                                        mesh_update,
                                        reviewed_table_mesh_exclusion_volumes,
                                    )
                                )
                                nvblox_table_triangles_removed += int(
                                    removed_triangles
                                )
                            with og.sim.editing_usd():
                                mesh_result = nvblox_renderer.apply(
                                    stage, mesh_update, calibration.sim_T_map
                                )
                            nvblox_apply_ms.append(
                                (time.perf_counter_ns() - mesh_apply_started) * 1.0e-6
                            )
                            if mesh_update.bridge_published_ns is not None:
                                nvblox_bridge_to_apply_ms.append(
                                    max(
                                        0.0,
                                        (time.time_ns() - mesh_update.bridge_published_ns)
                                        * 1.0e-6,
                                    )
                                )
                            nvblox_block_counts.append(float(mesh_result["current"]))
                            nvblox_vertex_counts.append(float(mesh_result["vertices"]))
                            nvblox_written_blocks += int(mesh_result["applied"])
                            nvblox_skipped_identical_blocks += int(
                                mesh_result["skipped_identical"]
                            )
                            latest_nvblox_metadata = {
                                "seq": mesh_update.seq,
                                "stamp_ns": mesh_update.stamp_ns,
                                "frame_id": mesh_update.frame_id,
                                "source": mesh_update.source,
                                "block_size_m": mesh_update.block_size_m,
                                "bridge_published_ns": mesh_update.bridge_published_ns,
                                "clear": mesh_update.clear,
                                **mesh_result,
                            }
                            nvblox_applied += 1
                        except Exception as exc:
                            nvblox_rejected += 1
                            error_stream.write(
                                json.dumps(
                                    {
                                        "message_type": "NVBLOX_MESH_REJECTED",
                                        "error_type": type(exc).__name__,
                                        "error": str(exc),
                                        "stamp_ns": time.time_ns(),
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                            error_stream.flush()
                    if nvblox_mesh_socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                        nvblox_deferred_cycles += 1
                if scene_evidence_socket is not None and scene_evidence_socket in ready:
                    scene_evidence_received += 1
                    evidence_apply_started = time.perf_counter_ns()
                    try:
                        evidence_header, evidence_points, evidence_colors = decode_scene_evidence(
                            scene_evidence_socket.recv()
                        )
                        if evidence_header.get("frame_id") != "map":
                            raise ValueError("incremental scene evidence frame_id must be 'map'")
                        if len(evidence_points) > args.map_pointcloud_max_points:
                            raise ValueError(
                                f"incremental scene evidence has {len(evidence_points)} points; "
                                f"limit is {args.map_pointcloud_max_points}"
                            )
                        evidence_points_sim = transform_cloud(
                            evidence_points, calibration.sim_T_map
                        )
                        if args.map_pointcloud_z_offset_m:
                            evidence_points_sim[:, 2] += args.map_pointcloud_z_offset_m
                        with og.sim.editing_usd():
                            set_usd_point_cloud(
                                stage,
                                map_evidence_prim_path,
                                evidence_points_sim,
                                evidence_colors,
                                args.map_pointcloud_point_size_m,
                            )
                        # Updating simulator handles here invalidates the late-added
                        # official G1 articulation view. UsdGeom.Points is visual
                        # only and is picked up by the normal render call.
                        scene_evidence_point_counts.append(float(len(evidence_points_sim)))
                        scene_evidence_apply_ms.append(
                            (time.perf_counter_ns() - evidence_apply_started) * 1.0e-6
                        )
                        latest_scene_evidence_metadata = evidence_header
                        scene_evidence_applied += 1
                    except Exception as exc:
                        scene_evidence_rejected += 1
                        error_stream.write(
                            json.dumps(
                                {
                                    "message_type": "SCENE_EVIDENCE_REJECTED",
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                    "stamp_ns": time.time_ns(),
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        error_stream.flush()
                if object_socket is not None and object_socket in ready:
                    for _object_number in range(args.object_max_updates_per_loop):
                        try:
                            object_payload = object_socket.recv_json(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if object_payload.get("message_type") == "EOS":
                            continue
                        object_received += 1
                        object_received_ns = time.time_ns()
                        object_apply_started = time.perf_counter_ns()
                        try:
                            object_id, sim_T_object, metadata = object_estimate_in_sim(
                                object_payload,
                                calibration,
                                allow_diagnostic_world_frame_as_sim=(
                                    args.accept_diagnostic_world_frame_as_sim
                                ),
                            )
                            estimate_asset_id = metadata.get("asset_id")
                            if (
                                estimate_asset_id is not None
                                and object_asset is not None
                                and estimate_asset_id != object_asset.asset_id
                            ):
                                raise ValueError(
                                    f"object asset mismatch: {estimate_asset_id!r} != "
                                    f"{object_asset.asset_id!r}"
                                )
                            if object_id not in object_slot_by_id:
                                used_slots = set(object_slot_by_id.values())
                                free_slots = [
                                    slot for slot in object_pool_ids if slot not in used_slots
                                ]
                                if not free_slots:
                                    raise ValueError(
                                        f"Coke-can pool exhausted at {len(object_slot_by_id)} objects"
                                    )
                                object_slot_by_id[object_id] = free_slots[0]
                            slot = object_slot_by_id[object_id]
                            position, quaternion = matrix_pose_xyzw(sim_T_object)
                            parent_value = (
                                metadata.get("parent_id"),
                                metadata.get("attachment_link"),
                            )
                            tracking_value = str(metadata.get("tracking_state"))
                            previous_parent = latest_object_parent.get(object_id)
                            previous_tracking = latest_object_tracking.get(object_id)
                            discontinuity = (
                                previous_parent is not None
                                and previous_parent != parent_value
                            ) or (
                                previous_tracking is not None
                                and previous_tracking != tracking_value
                            ) or bool(
                                metadata.get("temporal_gate_reacquired", False)
                            )
                            source_seq = int(
                                metadata.get("source_frame_seq")
                                if metadata.get("source_frame_seq") is not None
                                else object_received
                            )
                            previous_source_seq = latest_object_source_seq.get(
                                object_id
                            )
                            if (
                                previous_source_seq is not None
                                and source_seq - previous_source_seq > 3
                            ):
                                discontinuity = True
                            latest_object_source_seq[object_id] = source_seq
                            if args.disable_object_interpolation:
                                display_started = time.perf_counter_ns()
                                pool_objects[slot].set_position_orientation(
                                    position=th.tensor(position, dtype=th.float32),
                                    orientation=th.tensor(quaternion, dtype=th.float32),
                                    frame="world",
                                )
                                pool_objects[slot].visible = True
                                object_display_write_ms.append(
                                    (time.perf_counter_ns() - display_started) * 1.0e-6
                                )
                                object_display_pose_writes += 1
                                object_display_samples += 1
                                object_display_modes["immediate_measurement"] += 1
                                last_display_matrix[object_id] = sim_T_object.copy()
                            else:
                                object_pose_buffers.add(
                                    object_id,
                                    sim_T_object,
                                    receive_time_sec=time.monotonic(),
                                    source_seq=source_seq,
                                    discontinuity=discontinuity,
                                )
                                # Visibility is enabled immediately, while the first
                                # render owns the actual transform write.
                                pool_objects[slot].visible = True
                            accepted_ns = time.time_ns()
                            object_apply_ms.append(
                                (time.perf_counter_ns() - object_apply_started) * 1.0e-6
                            )
                            finished_ns = metadata.get("estimate_finished_ns")
                            if isinstance(finished_ns, int) and finished_ns > 0:
                                finished_by_seq = object_finished_ns_by_seq.setdefault(
                                    object_id, {}
                                )
                                finished_by_seq[source_seq] = finished_ns
                                while len(finished_by_seq) > 8:
                                    del finished_by_seq[min(finished_by_seq)]
                                if args.disable_object_interpolation:
                                    object_estimate_to_apply_ms.append(
                                        max(0.0, (accepted_ns - finished_ns) * 1.0e-6)
                                    )
                                    last_latency_source_seq[object_id] = source_seq
                            object_transform_rules[str(metadata["transform_rule"])] += 1
                            object_tracking_states[tracking_value] += 1
                            if previous_parent != parent_value:
                                object_parent_transitions.append(
                                    {
                                        "object_id": object_id,
                                        "parent_id": parent_value[0],
                                        "attachment_link": parent_value[1],
                                        "tracking_state": metadata.get("tracking_state"),
                                        "applied_ns": accepted_ns,
                                    }
                                )
                                latest_object_parent[object_id] = parent_value
                            latest_object_tracking[object_id] = tracking_value
                            object_applied += 1
                            record = {
                                "status": "APPLIED",
                                "received_ns": object_received_ns,
                                "applied_ns": accepted_ns,
                                "object_id": object_id,
                                "pool_slot": slot,
                                "position_m": position.astype(float).tolist(),
                                "quaternion_xyzw": quaternion.astype(float).tolist(),
                                "display_policy": (
                                    "immediate_measurement"
                                    if args.disable_object_interpolation
                                    else "bounded_receive_clock_se3_interpolation_no_extrapolation"
                                ),
                                "display_discontinuity_reset": discontinuity,
                                **metadata,
                            }
                        except Exception as exc:
                            object_rejected += 1
                            record = {
                                "status": "REJECTED",
                                "received_ns": object_received_ns,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "schema_version": object_payload.get("schema_version"),
                            }
                        object_stream.write(
                            json.dumps(record, separators=(",", ":"), sort_keys=True)
                            + "\n"
                        )
                        if (object_applied + object_rejected) % 10 == 0:
                            object_stream.flush()
                    if object_socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                        object_deferred_cycles += 1
                if state_socket in ready:
                    payload = state_socket.recv_json()
                    received += 1
                    while True:
                        try:
                            payload = state_socket.recv_json(flags=zmq.NOBLOCK)
                            received += 1
                            drained += 1
                        except zmq.Again:
                            break
                    received_ns = time.time_ns()
                    last_state_at = time.monotonic()
                    try:
                        state = G1State.from_dict(payload)
                        if args.require_live_g1:
                            require_live_source(
                                state.source,
                                allowed={"unitree_sdk2py_read_only"},
                            )
                        source_counts[state.source] += 1
                        live_states += int(state.source == "unitree_sdk2py_read_only")
                        mock_states += int(state.source != "unitree_sdk2py_read_only")
                        missing_left += int(state.left_hand is None)
                        missing_right += int(state.right_hand is None)
                        positions, indices, selected_names = resolve_joint_targets(
                            state, dof_names, include_legs=args.include_legs
                        )
                        selected_joint_count_counts[len(selected_names)] += 1
                        # The joint-state ZMQ stream can become readable a few
                        # milliseconds before the first authoritative map pose
                        # UDP datagram.  In a live-map session there is no
                        # permitted fallback transform for that interval.  Hold
                        # those startup samples instead of misclassifying them
                        # as malformed states; once the first map pose has been
                        # seen, any later stale/missing pose still fails closed.
                        if live_map_session is not None and last_odom is None:
                            startup_states_waiting_for_navigation_pose += 1
                            continue
                        root_input = None if state.root_pose is None else root_matrix(
                            state.root_pose.position_m, state.root_pose.quaternion_xyzw
                        )
                        root_reference_frame = (
                            None if state.root_pose is None else state.root_pose.frame_id
                        )
                        root_source = "none"
                        if state.root_pose is not None:
                            root_source = state.root_pose.source
                        if last_odom is not None and time.time_ns() - last_odom[2] <= int(args.odom_max_age_sec * 1.0e9):
                            root_input = last_odom[0]
                            root_reference_frame = last_odom[3]
                            root_source = (
                                "navigation_map_pose_udp"
                                if str(last_odom[3]).lstrip("/") == "map"
                                else "legacy_reference_pose_udp"
                            )
                        if root_input is None:
                            raise ValueError("state contains no root pose and no fresh dog_odom UDP sample")
                        assert root_reference_frame is not None
                        root_reference_frame_counts[root_reference_frame] += 1
                        root_source_counts[root_source] += 1
                        if production_calibration:
                            map_T_root, root_transform_rule = map_pose_from_reference(
                                root_reference_frame,
                                root_input,
                                map_reference_alignment,
                            )
                        elif map_reference_alignment is not None:
                            map_T_root, root_transform_rule = map_pose_from_reference(
                                root_reference_frame,
                                root_input,
                                map_reference_alignment,
                            )
                        else:
                            map_T_root = root_input
                            root_transform_rule = (
                                "diagnostic_reference_treated_as_map"
                            )
                        root_contract_applied = False
                        if (
                            live_map_session is not None
                            and root_source == "navigation_map_pose_udp"
                        ):
                            if (
                                str(root_reference_frame).lstrip("/")
                                != live_map_session.map_frame_id
                            ):
                                raise ValueError(
                                    "navigation root frame does not match the live map-session contract"
                                )
                            map_T_root = live_map_session.map_T_articulation_root(
                                map_T_root
                            )
                            root_transform_rule += (
                                f"_then_{live_map_session.base_frame_id}_T_"
                                f"{live_map_session.articulation_root_frame_id}"
                            )
                            root_contract_applied = True
                            articulation_root_transform_applied += 1
                        root_transform_rule_counts[root_transform_rule] += 1
                        if args.diagnostic_anchor_root_planar_to_first_sample:
                            if diagnostic_root_planar_anchor is None:
                                initial_yaw = math.atan2(
                                    float(map_T_root[1, 0]),
                                    float(map_T_root[0, 0]),
                                )
                                cosine, sine = (
                                    math.cos(initial_yaw),
                                    math.sin(initial_yaw),
                                )
                                first_planar = np.eye(4, dtype=np.float64)
                                first_planar[:3, :3] = np.asarray(
                                    [
                                        [cosine, -sine, 0.0],
                                        [sine, cosine, 0.0],
                                        [0.0, 0.0, 1.0],
                                    ]
                                )
                                first_planar[:2, 3] = map_T_root[:2, 3]
                                diagnostic_root_planar_anchor = np.linalg.inv(
                                    first_planar
                                )
                            map_T_root = (
                                diagnostic_root_planar_anchor @ map_T_root
                            )
                        elif args.diagnostic_anchor_root_yaw_to_first_sample:
                            if diagnostic_root_initial_yaw_rad is None:
                                diagnostic_root_initial_yaw_rad = math.atan2(
                                    float(map_T_root[1, 0]),
                                    float(map_T_root[0, 0]),
                                )
                            anchor_yaw = -diagnostic_root_initial_yaw_rad
                            cosine, sine = math.cos(anchor_yaw), math.sin(anchor_yaw)
                            root_heading_anchor = np.eye(4, dtype=np.float64)
                            root_heading_anchor[:3, :3] = np.asarray(
                                [
                                    [cosine, -sine, 0.0],
                                    [sine, cosine, 0.0],
                                    [0.0, 0.0, 1.0],
                                ],
                                dtype=np.float64,
                            )
                            map_T_root = root_heading_anchor @ map_T_root
                        sim_T_root = calibration.sim_T_map @ map_T_root
                        if abs(args.diagnostic_root_presentation_yaw_offset_deg) > 1.0e-9:
                            yaw = math.radians(
                                args.diagnostic_root_presentation_yaw_offset_deg
                            )
                            cosine, sine = math.cos(yaw), math.sin(yaw)
                            root_presentation = np.eye(4, dtype=np.float64)
                            root_presentation[:3, :3] = np.asarray(
                                [
                                    [cosine, -sine, 0.0],
                                    [sine, cosine, 0.0],
                                    [0.0, 0.0, 1.0],
                                ],
                                dtype=np.float64,
                            )
                            sim_T_root = sim_T_root @ root_presentation
                        # The temporary diagnostic transform has no surveyed floor
                        # anchor. Keep its visual-only height correction explicit,
                        # sim-frame aligned, and auditable instead of mutating odom.
                        sim_T_root[2, 3] += args.diagnostic_root_z_offset_m
                        root_position, root_quaternion_xyzw = matrix_pose_xyzw(sim_T_root)
                        root_position_tensor = th.tensor(root_position, dtype=th.float32)
                        root_orientation_tensor = th.tensor(
                            xyzw_to_wxyz(root_quaternion_xyzw), dtype=th.float32
                        )
                        positions_tensor = th.tensor(positions, dtype=th.float32)
                        indices_tensor = th.tensor(indices, dtype=th.int64)
                        apply_started = time.perf_counter_ns()
                        robot.set_world_pose(
                            position=root_position_tensor,
                            orientation=root_orientation_tensor,
                        )
                        robot.set_joint_positions(positions_tensor, joint_indices=indices_tensor)
                        robot.set_joint_velocities(th.zeros_like(positions_tensor), joint_indices=indices_tensor)
                        if stopped["value"]:
                            break
                        physics_view = SimulationManager.get_physics_sim_view()
                        if physics_view is None:
                            raise RuntimeError("PhysX simulation view disappeared while applying G1 state")
                        physics_view.update_articulations_kinematic()
                        links = as_numpy(robot._articulation_view._physics_view.get_link_transforms()).reshape(
                            1, len(body_names), 7
                        )[0]
                        # The articulation is referenced after OmniGibson creates
                        # its Fabric hierarchy. Automatic PhysX publication leaves
                        # these late-added visual prims at their authored poses, so
                        # explicitly publish every link world transform used by FK.
                        fabric_write_started = time.perf_counter_ns()
                        for body_path, link_pose in zip(body_prim_paths, links, strict=True):
                            og.sim.fabric_hierarchy.set_world_xform(
                                usdrt.Sdf.Path(body_path),
                                fabric_world_matrix(usdrt.Gf, link_pose),
                            )
                        og.sim.fabric_hierarchy.update_world_xforms()
                        fabric_link_write_ms.append((time.perf_counter_ns() - fabric_write_started) * 1.0e-6)
                        translation_errors = []
                        rotation_errors = []
                        for body_path, link_pose in zip(body_prim_paths, links, strict=True):
                            fabric_matrix = og.sim.fabric_hierarchy.get_world_xform(usdrt.Sdf.Path(body_path))
                            fabric_position = np.asarray(fabric_matrix.ExtractTranslation(), dtype=np.float64)
                            fabric_quaternion = fabric_matrix.ExtractRotationQuat()
                            fabric_imaginary = fabric_quaternion.GetImaginary()
                            fabric_xyzw = np.asarray(
                                [
                                    fabric_imaginary[0],
                                    fabric_imaginary[1],
                                    fabric_imaginary[2],
                                    fabric_quaternion.GetReal(),
                                ],
                                dtype=np.float64,
                            )
                            expected_xyzw = np.asarray(link_pose[3:7], dtype=np.float64)
                            fabric_xyzw /= np.linalg.norm(fabric_xyzw)
                            expected_xyzw /= np.linalg.norm(expected_xyzw)
                            quaternion_dot = float(np.clip(abs(np.dot(fabric_xyzw, expected_xyzw)), 0.0, 1.0))
                            translation_errors.append(float(np.linalg.norm(fabric_position - link_pose[:3])))
                            rotation_errors.append(float(2.0 * np.arccos(quaternion_dot)))
                        fabric_link_translation_error_m.append(max(translation_errors))
                        fabric_link_rotation_error_rad.append(max(rotation_errors))
                        if (
                            not args.fixed_viewer_camera
                            and not viewer_camera_centered
                            and og.sim.viewer_camera is not None
                        ):
                            camera_position = root_position + np.asarray([1.8, -1.8, 0.45], dtype=np.float32)
                            camera_target = root_position + np.asarray([0.0, 0.0, -0.15], dtype=np.float32)
                            og.sim.viewer_camera.set_position_orientation(
                                position=th.tensor(camera_position),
                                orientation=th.tensor(look_at_quat_opengl(camera_position, camera_target)),
                                frame="world",
                            )
                            viewer_camera_centered = True
                        if (
                            args.fixed_viewer_camera
                            and not viewer_operation_camera_switched
                            and args.viewer_operation_switch_g1_seq >= 0
                            and state.seq >= args.viewer_operation_switch_g1_seq
                            and og.sim.viewer_camera is not None
                        ):
                            operation_camera_position = np.asarray(
                                args.viewer_operation_camera_position_m,
                                dtype=np.float32,
                            )
                            operation_camera_target = np.asarray(
                                args.viewer_operation_camera_target_m,
                                dtype=np.float32,
                            )
                            og.sim.viewer_camera.set_position_orientation(
                                position=th.tensor(operation_camera_position),
                                orientation=th.tensor(
                                    look_at_quat_opengl(
                                        operation_camera_position,
                                        operation_camera_target,
                                    )
                                ),
                                frame="world",
                            )
                            viewer_operation_camera_switched = True
                            viewer_operation_camera_switch_seq = state.seq
                        apply_finished_ns = time.time_ns()
                        apply_ms.append((time.perf_counter_ns() - apply_started) * 1.0e-6)
                        host_receive_to_apply_ms.append((apply_finished_ns - received_ns) * 1.0e-6)
                        readback = as_numpy(robot.get_joint_positions(joint_indices=indices_tensor)).astype(np.float64)
                        max_error = float(np.max(np.abs(readback - positions))) if positions.size else 0.0
                        joint_readback_error_rad.append(max_error)
                        left_foot_position = links[left_foot_link_index, :3].astype(float)
                        right_foot_position = links[right_foot_link_index, :3].astype(float)
                        left_foot_link_z_m.append(float(left_foot_position[2]))
                        right_foot_link_z_m.append(float(right_foot_position[2]))
                        minimum_link_origin_z_m.append(float(np.min(links[:, 2])))
                        if root_contract_applied:
                            map_root_minimum_link_origin_z_m.append(
                                minimum_link_origin_z_m[-1]
                            )
                            current_floor_alignment_verified = bool(
                                minimum_link_origin_z_m[-1]
                                >= floor_top_z_m
                                - args.maximum_link_origin_floor_penetration_m
                            )
                            if (
                                len(map_root_minimum_link_origin_z_m) == 1
                                or len(map_root_minimum_link_origin_z_m) % 10 == 0
                                or not current_floor_alignment_verified
                            ):
                                atomic_json(
                                    runtime_status_path,
                                    {
                                        "schema_version": (
                                            "dream/g1-omnigibson-runtime-status/v1"
                                        ),
                                        "wall_time_ns": time.time_ns(),
                                        "navigation_base_frame_id": (
                                            live_map_session.base_frame_id
                                        ),
                                        "articulation_root_frame_id": (
                                            live_map_session.articulation_root_frame_id
                                        ),
                                        "base_T_articulation_root": (
                                            live_map_session.base_T_articulation_root
                                            .astype(float)
                                            .tolist()
                                        ),
                                        "articulation_root_transform_applied": (
                                            articulation_root_transform_applied
                                        ),
                                        "minimum_link_origin_z_m": (
                                            minimum_link_origin_z_m[-1]
                                        ),
                                        "floor_top_z_m": floor_top_z_m,
                                        "maximum_link_origin_floor_penetration_m": (
                                            args.maximum_link_origin_floor_penetration_m
                                        ),
                                        "articulation_floor_alignment_verified": (
                                            current_floor_alignment_verified
                                        ),
                                    },
                                )
                        fk = {
                            "schema_version": G1_FK_SCHEMA_VERSION,
                            "message_type": "G1_FK",
                            "state_seq": state.seq,
                            "source": state.source,
                            "received_ns": received_ns,
                            "applied_ns": apply_finished_ns,
                            "calibration_id": calibration.calibration_id,
                            "diagnostic_root_z_offset_m": args.diagnostic_root_z_offset_m,
                            "root_source": root_source,
                            "root": {
                                "position_m": root_position.astype(float).tolist(),
                                "quaternion_xyzw": root_quaternion_xyzw.astype(float).tolist(),
                            },
                            "left_hand": {
                                "link_name": left_link,
                                "position_m": links[left_link_index, :3].astype(float).tolist(),
                                "quaternion_xyzw": links[left_link_index, 3:7].astype(float).tolist(),
                            },
                            "right_hand": {
                                "link_name": right_link,
                                "position_m": links[right_link_index, :3].astype(float).tolist(),
                                "quaternion_xyzw": links[right_link_index, 3:7].astype(float).tolist(),
                            },
                            "left_foot": {
                                "link_name": left_foot_link,
                                "position_m": left_foot_position.tolist(),
                                "quaternion_xyzw": links[left_foot_link_index, 3:7].astype(float).tolist(),
                            },
                            "right_foot": {
                                "link_name": right_foot_link,
                                "position_m": right_foot_position.tolist(),
                                "quaternion_xyzw": links[right_foot_link_index, 3:7].astype(float).tolist(),
                            },
                            "minimum_link_origin_z_m": minimum_link_origin_z_m[-1],
                            "selected_joint_names": list(selected_names),
                            "joint_readback_max_error_rad": max_error,
                            "left_hand_state_available": state.left_hand is not None,
                            "right_hand_state_available": state.right_hand is not None,
                        }
                        fk_socket.send_json(fk)
                        ack_stream.write(json.dumps(fk, separators=(",", ":"), sort_keys=True) + "\n")
                        if applied % 10 == 0:
                            ack_stream.flush()
                        applied += 1
                    except Exception as exc:
                        rejected += 1
                        error_stream.write(
                            json.dumps(
                                {
                                    "received_index": received,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                    "stamp_ns": time.time_ns(),
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        error_stream.flush()
                now = time.monotonic()
                if now >= next_render:
                    if not args.disable_object_interpolation:
                        query_time = now - args.object_interpolation_delay_ms * 0.001
                        for object_id in object_pose_buffers.object_ids:
                            sample = object_pose_buffers.sample(object_id, query_time)
                            if sample is None or object_id not in object_slot_by_id:
                                continue
                            object_display_samples += 1
                            object_display_modes[sample.mode] += 1
                            previous_matrix = last_display_matrix.get(object_id)
                            if previous_matrix is not None and np.allclose(
                                previous_matrix, sample.matrix, atol=1.0e-10, rtol=0.0
                            ):
                                continue
                            slot = object_slot_by_id[object_id]
                            display_matrix = sample.matrix
                            display_limited = False
                            if (
                                previous_matrix is not None
                                and args.object_display_max_linear_speed_mps > 0.0
                            ):
                                display_matrix, display_limited = bounded_display_pose_step(
                                    previous_matrix,
                                    sample.matrix,
                                    delta_sec=(
                                        now
                                        - last_display_time_sec.get(
                                            object_id, now - 1.0 / args.viewer_render_hz
                                        )
                                    ),
                                    maximum_linear_speed_mps=(
                                        args.object_display_max_linear_speed_mps
                                    ),
                                    maximum_angular_speed_deg_s=(
                                        args.object_display_max_angular_speed_deg_s
                                    ),
                                )
                                if display_limited:
                                    object_display_modes["rate_limited_pose_chase"] += 1
                            position, quaternion = matrix_pose_xyzw(display_matrix)
                            display_started = time.perf_counter_ns()
                            pool_objects[slot].set_position_orientation(
                                position=th.tensor(position, dtype=th.float32),
                                orientation=th.tensor(quaternion, dtype=th.float32),
                                frame="world",
                            )
                            pool_objects[slot].visible = True
                            display_ns = time.time_ns()
                            object_display_write_ms.append(
                                (time.perf_counter_ns() - display_started) * 1.0e-6
                            )
                            object_display_pose_writes += 1
                            last_display_matrix[object_id] = display_matrix.copy()
                            last_display_time_sec[object_id] = now
                            latency_seq = sample.source_seq_end
                            finished_ns = object_finished_ns_by_seq.get(
                                object_id, {}
                            ).get(latency_seq)
                            if (
                                finished_ns is not None
                                and last_latency_source_seq.get(object_id) != latency_seq
                            ):
                                object_estimate_to_apply_ms.append(
                                    max(0.0, (display_ns - finished_ns) * 1.0e-6)
                                )
                                last_latency_source_seq[object_id] = latency_seq
                    render_started = time.perf_counter_ns()
                    og.sim.render()
                    render_ms.append((time.perf_counter_ns() - render_started) * 1.0e-6)
                    next_render = now + 1.0 / max(args.viewer_render_hz, 1.0)
                elif not ready:
                    time.sleep(min(0.002, next_render - now))

        elapsed = time.monotonic() - started
        fabric_translation_tolerance_m = 1.0e-5
        fabric_rotation_tolerance_rad = 1.0e-5
        viewer_sync_verified = (
            bool(fabric_link_translation_error_m)
            and bool(fabric_link_rotation_error_rad)
            and max(fabric_link_translation_error_m) <= fabric_translation_tolerance_m
            and max(fabric_link_rotation_error_rad) <= fabric_rotation_tolerance_rad
        )
        object_sync_verified = (
            not args.object_estimate_subscribe_endpoint
            or (args.allow_empty_object_stream and object_received == 0)
            or (
                object_applied > 0
                and object_rejected == 0
                and object_display_pose_writes > 0
            )
        )
        scene_evidence_sync_verified = (
            not args.scene_evidence_subscribe_endpoint
            or (scene_evidence_applied > 0 and scene_evidence_rejected == 0)
        )
        nvblox_collision_prim_count = sum(
            1
            for prim in stage.Traverse()
            if str(prim.GetPath()).startswith(nvblox_renderer.root_path)
            and prim.HasAPI(UsdPhysics.CollisionAPI)
        )
        nvblox_mesh_sync_verified = (
            not args.nvblox_mesh_subscribe_endpoint
            or (
                nvblox_applied > 0
                and nvblox_rejected == 0
                and nvblox_collision_prim_count == 0
            )
        )
        live_g1_verified = (
            not args.require_live_g1
            or (live_states > 0 and mock_states == 0)
        )
        articulation_floor_alignment_verified = (
            live_map_session is None
            or (
                articulation_root_transform_applied > 0
                and bool(map_root_minimum_link_origin_z_m)
                and min(map_root_minimum_link_origin_z_m)
                >= floor_top_z_m
                - args.maximum_link_origin_floor_penetration_m
            )
        )
        report = {
            "schema_version": "dream/g1-omnigibson-mirror-report/v1",
            "status": (
                "PASS"
                if applied > 0
                and rejected == 0
                and viewer_sync_verified
                and object_sync_verified
                and scene_evidence_sync_verified
                and nvblox_mesh_sync_verified
                and live_g1_verified
                and articulation_floor_alignment_verified
                else "FAIL"
            ),
            "official_unitree_usd": str(usd_path),
            "usd_sha256": "01677e6ab1d321e72533dc42393500c17655584d7f272b328857ab5080ef7c98",
            "articulation_path": articulation_path,
            "dof_count": len(dof_names),
            "body_count": len(body_names),
            "dof_names": list(dof_names),
            "left_fk_link": left_link,
            "right_fk_link": right_link,
            "left_foot_link": left_foot_link,
            "right_foot_link": right_foot_link,
            "received_states": received,
            "drained_stale_states": drained,
            "applied_states": applied,
            "rejected_states": rejected,
            "startup_states_waiting_for_navigation_pose": (
                startup_states_waiting_for_navigation_pose
            ),
            "source_counts": dict(source_counts),
            "selected_joint_count_counts": {str(key): value for key, value in selected_joint_count_counts.items()},
            "root_source_counts": dict(root_source_counts),
            "root_reference_frame_counts": dict(root_reference_frame_counts),
            "root_transform_rule_counts": dict(root_transform_rule_counts),
            "navigation_base_frame_id": (
                None if live_map_session is None else live_map_session.base_frame_id
            ),
            "articulation_root_frame_id": (
                None
                if live_map_session is None
                else live_map_session.articulation_root_frame_id
            ),
            "base_T_articulation_root": (
                None
                if live_map_session is None
                else live_map_session.base_T_articulation_root.astype(float).tolist()
            ),
            "articulation_root_transform_applied": articulation_root_transform_applied,
            "articulation_floor_alignment_verified": articulation_floor_alignment_verified,
            "maximum_link_origin_floor_penetration_m": args.maximum_link_origin_floor_penetration_m,
            "map_root_minimum_link_origin_z_m": {
                "count": len(map_root_minimum_link_origin_z_m),
                "min": (
                    None
                    if not map_root_minimum_link_origin_z_m
                    else min(map_root_minimum_link_origin_z_m)
                ),
                "median": (
                    None
                    if not map_root_minimum_link_origin_z_m
                    else float(np.median(map_root_minimum_link_origin_z_m))
                ),
            },
            "missing_left_hand_states": missing_left,
            "missing_right_hand_states": missing_right,
            "apply_ms": distribution(apply_ms),
            "host_receive_to_apply_ms": distribution(host_receive_to_apply_ms),
            "joint_readback_max_error_rad": distribution(joint_readback_error_rad),
            "fabric_link_write_ms": distribution(fabric_link_write_ms),
            "fabric_link_translation_error_m": distribution(fabric_link_translation_error_m),
            "fabric_link_translation_tolerance_m": fabric_translation_tolerance_m,
            "fabric_link_rotation_error_rad": distribution(fabric_link_rotation_error_rad),
            "fabric_link_rotation_tolerance_rad": fabric_rotation_tolerance_rad,
            "fabric_verified_body_count": len(body_names),
            "viewer_sync_verified": viewer_sync_verified,
            "object_sync_enabled": bool(args.object_estimate_subscribe_endpoint),
            "object_sync_verified": object_sync_verified,
            "object_observation_required": not args.allow_empty_object_stream,
            "empty_object_stream_accepted": bool(
                args.object_estimate_subscribe_endpoint
                and args.allow_empty_object_stream
                and object_received == 0
            ),
            "object_asset_id": None if object_asset is None else object_asset.asset_id,
            "object_asset_visual_usd": (
                None if object_asset is None else str(object_asset.visual_usd)
            ),
            "object_received_estimates": object_received,
            "object_applied_estimates": object_applied,
            "object_rejected_estimates": object_rejected,
            "object_max_updates_per_loop": args.object_max_updates_per_loop,
            "object_deferred_cycles": object_deferred_cycles,
            "object_id_to_pool_slot": object_slot_by_id,
            "object_apply_ms": distribution(object_apply_ms),
            "object_estimate_to_apply_ms": distribution(
                object_estimate_to_apply_ms
            ),
            "object_source_estimate_hz": object_applied / max(elapsed, 1.0e-9),
            "object_interpolation_enabled": not args.disable_object_interpolation,
            "object_interpolation_delay_ms": args.object_interpolation_delay_ms,
            "object_interpolation_policy": (
                "bounded_receive_clock_se3_interpolation_no_extrapolation"
                if not args.disable_object_interpolation
                else "immediate_measurement"
            ),
            "object_display_max_linear_speed_mps": (
                args.object_display_max_linear_speed_mps
            ),
            "object_display_max_angular_speed_deg_s": (
                args.object_display_max_angular_speed_deg_s
            ),
            "object_display_pose_writes": object_display_pose_writes,
            "object_display_pose_write_hz": object_display_pose_writes
            / max(elapsed, 1.0e-9),
            "object_display_samples": object_display_samples,
            "object_display_modes": dict(object_display_modes),
            "object_display_write_ms": distribution(object_display_write_ms),
            "object_transform_rules": dict(object_transform_rules),
            "object_tracking_states": dict(object_tracking_states),
            "object_parent_transitions": object_parent_transitions,
            "object_world_frame_diagnostic_override": (
                args.accept_diagnostic_world_frame_as_sim
            ),
            "ground_truth_consumed": False,
            "table_proxy_enabled": args.add_table_proxy,
            "table_enabled": table_enabled,
            "table_asset": (
                None
                if not table_enabled
                else (
                    {"type": "procedural_round_pedestal", "radius_m": args.round_table_radius_m}
                    if round_table_enabled
                    else {"category": args.table_category, "model": args.table_model}
                )
            ),
            "table_size_m": list(args.table_size_m),
            "table_top_z_m": args.table_top_z_m,
            "table_collision_proxy_enabled": (
                legacy_table_enabled and not args.disable_table_collision_proxy
            ),
            "reviewed_coarse_object_count": len(reviewed_active_objects),
            "reviewed_coarse_rendering": (
                None
                if not reviewed_active_objects
                else "bbox_cubes_except_square_table_1_and_round_table_2"
            ),
            "reviewed_largest_table_asset_object_id": reviewed_asset_table_id,
            "reviewed_round_table_asset_object_ids": reviewed_round_table_ids,
            "live_support_surface_path": (
                None if live_support_path is None else str(live_support_path)
            ),
            "live_support_updates_applied": live_support_updates_applied,
            "live_support_updates_rejected": live_support_updates_rejected,
            "latest_live_support_surface": latest_live_support_surface,
            "exclude_reviewed_table_mesh": bool(
                args.exclude_reviewed_table_mesh
            ),
            "reviewed_table_mesh_exclusion_volumes": (
                reviewed_table_mesh_exclusion_volumes
            ),
            "reviewed_mesh_triangles_removed": reviewed_mesh_triangles_removed,
            "static_map_evidence": (
                None if static_map_evidence is None else static_map_evidence.summary()
            ),
            "reviewed_map_mesh": (
                None
                if reviewed_map_mesh is None
                else {
                    "path": str(reviewed_map_mesh["path"][0]),
                    "vertices": int(reviewed_map_mesh["vertices"].shape[0]),
                    "triangles": int(reviewed_map_mesh["triangles"].shape[0]),
                    "prim_path": "/World/ReviewedNvbloxMesh",
                    "visual_only": True,
                }
            ),
            "map_evidence_prim_path": (
                map_evidence_prim_path
                if static_map_evidence is not None or args.scene_evidence_subscribe_endpoint
                else None
            ),
            "map_evidence_collision_enabled": False,
            "map_pointcloud_z_offset_m": args.map_pointcloud_z_offset_m,
            "scene_evidence_endpoint": args.scene_evidence_subscribe_endpoint or None,
            "scene_evidence_received": scene_evidence_received,
            "scene_evidence_applied": scene_evidence_applied,
            "scene_evidence_rejected": scene_evidence_rejected,
            "scene_evidence_sync_verified": scene_evidence_sync_verified,
            "scene_evidence_point_counts": distribution(scene_evidence_point_counts),
            "scene_evidence_apply_ms": distribution(scene_evidence_apply_ms),
            "latest_scene_evidence_metadata": latest_scene_evidence_metadata,
            "nvblox_mesh_endpoint": args.nvblox_mesh_subscribe_endpoint or None,
            "nvblox_mesh_received": nvblox_received,
            "nvblox_mesh_applied": nvblox_applied,
            "nvblox_mesh_rejected": nvblox_rejected,
            "nvblox_mesh_sync_verified": nvblox_mesh_sync_verified,
            "nvblox_mesh_apply_ms": distribution(nvblox_apply_ms),
            "nvblox_mesh_bridge_to_apply_ms": distribution(
                nvblox_bridge_to_apply_ms
            ),
            "nvblox_mesh_block_counts": distribution(nvblox_block_counts),
            "nvblox_mesh_vertex_counts": distribution(nvblox_vertex_counts),
            "nvblox_mesh_max_updates_per_loop": args.nvblox_max_updates_per_loop,
            "nvblox_mesh_written_blocks": nvblox_written_blocks,
            "nvblox_mesh_skipped_identical_blocks": nvblox_skipped_identical_blocks,
            "nvblox_table_triangles_removed": nvblox_table_triangles_removed,
            "nvblox_mesh_deferred_cycles": nvblox_deferred_cycles,
            "nvblox_mesh_sequence_gaps": nvblox_renderer.store.sequence_gaps,
            "latest_nvblox_mesh_metadata": latest_nvblox_metadata,
            "nvblox_mesh_prim_path": nvblox_renderer.root_path,
            "nvblox_collision_enabled": False,
            "nvblox_collision_api_prim_count": nvblox_collision_prim_count,
            "require_live_nvblox": args.require_live_nvblox,
            "left_foot_link_z_m": distribution(left_foot_link_z_m),
            "right_foot_link_z_m": distribution(right_foot_link_z_m),
            "minimum_link_origin_z_m": distribution(minimum_link_origin_z_m),
            "render_ms": distribution(render_ms),
            "measured_render_fps": len(render_ms) / max(elapsed, 1.0e-9),
            "calibration_id": calibration.calibration_id,
            "calibration_readiness": calibration.readiness,
            "map_reference_alignment": (
                None
                if map_reference_alignment is None
                else map_reference_alignment.to_dict()
            ),
            "diagnostic_root_z_offset_m": args.diagnostic_root_z_offset_m,
            "diagnostic_root_presentation_yaw_offset_deg": (
                args.diagnostic_root_presentation_yaw_offset_deg
            ),
            "diagnostic_anchor_root_yaw_to_first_sample": (
                args.diagnostic_anchor_root_yaw_to_first_sample
            ),
            "diagnostic_anchor_root_planar_to_first_sample": (
                args.diagnostic_anchor_root_planar_to_first_sample
            ),
            "diagnostic_root_planar_anchor": (
                None
                if diagnostic_root_planar_anchor is None
                else diagnostic_root_planar_anchor.astype(float).tolist()
            ),
            "diagnostic_root_initial_yaw_deg": (
                None
                if diagnostic_root_initial_yaw_rad is None
                else math.degrees(diagnostic_root_initial_yaw_rad)
            ),
            "floor_prim_path": floor_prim_path,
            "floor_top_z_m": floor_top_z_m,
            "live_g1_state_consumed": live_states > 0,
            "mock_state_consumed": mock_states > 0,
            "require_live_g1": args.require_live_g1,
            "live_g1_verified": live_g1_verified,
            "host_source_clock_sync_verified": False,
            "root_translation_sync_requires_dog_odom": True,
            "surveyed_sim_map_requires_map_frame_root_or_alignment": True,
            "viewer_link_transform_mode": "explicit_fabric_world_xform",
            "viewer_camera_mode": "fixed_scene" if args.fixed_viewer_camera else "follow_first_g1_root",
            "viewer_camera_position_m": list(args.viewer_camera_position_m),
            "viewer_camera_target_m": list(args.viewer_camera_target_m),
            "viewer_operation_camera_switch_requested_seq": args.viewer_operation_switch_g1_seq,
            "viewer_operation_camera_switched": viewer_operation_camera_switched,
            "viewer_operation_camera_switch_seq": viewer_operation_camera_switch_seq,
            "viewer_operation_camera_position_m": list(
                args.viewer_operation_camera_position_m
            ),
            "viewer_operation_camera_target_m": list(
                args.viewer_operation_camera_target_m
            ),
            "elapsed_wall_sec": elapsed,
            "main_loop_cycles": main_loop_cycles,
        }
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        state_socket.close(linger=0)
        if object_socket is not None:
            object_socket.close(linger=0)
        if scene_evidence_socket is not None:
            scene_evidence_socket.close(linger=0)
        if nvblox_mesh_socket is not None:
            nvblox_mesh_socket.close(linger=0)
        fk_socket.close(linger=0)
        context.term()
        if odom_socket is not None:
            odom_socket.close()
        return 0 if report["status"] == "PASS" else 2
    finally:
        og.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
