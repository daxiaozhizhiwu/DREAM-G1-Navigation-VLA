"""No-oracle multi-instance validation utilities for three identical bottles.

The RGB-D transport intentionally contains no object identifier, instance mask,
or object pose.  Instance proposals are recovered by the estimator process from
metric depth, camera calibration, and the known tabletop support plane.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from dream.twin.pose_validation_demo import (
    BOTTLE_EXTENTS_M,
    BOTTLE_PARTS,
    BottleSpec,
    TABLE_CENTER_Z_M,
    TABLE_SIZE_M,
    TABLE_SURFACE_Z_M,
    bottle_part_world_pose,
    interpolate_bottle_pose,
    pose_components,
    pose_matrix,
)


IDENTICAL_RGBD_SCHEMA_VERSION = "dream/foundationpose-identical-rgbd/v1"
IDENTICAL_ESTIMATE_SCHEMA_VERSION = "dream/foundationpose-identical-estimate/v1"
IDENTICAL_GROUND_TRUTH_SCHEMA_VERSION = "dream/foundationpose-identical-ground-truth/v1"
IDENTICAL_TWIN_ACK_SCHEMA_VERSION = "dream/foundationpose-identical-twin-ack/v1"
IDENTICAL_ASSET_ID = "identical_bottle_temporary_metric_proxy"
IDENTICAL_SEMANTIC_CLASS = "bottle_of_coke"
IDENTICAL_COLOR_RGB = (194, 36, 42)
TRACK_IDS = ("bottle_track_001", "bottle_track_002", "bottle_track_003")
SOURCE_TRUTH_IDS = ("truth_instance_a", "truth_instance_b", "truth_instance_c")


IDENTICAL_SOURCE_SPECS = tuple(
    BottleSpec(
        truth_id,
        IDENTICAL_SEMANTIC_CLASS,
        IDENTICAL_COLOR_RGB,
        initial,
        variant,
    )
    for truth_id, initial, variant in zip(
        SOURCE_TRUTH_IDS,
        (
            (-0.32, 0.04, TABLE_SURFACE_Z_M + 0.075),
            (0.0, 0.04, TABLE_SURFACE_Z_M + 0.075),
            (0.32, 0.04, TABLE_SURFACE_Z_M + 0.075),
        ),
        (0, 1, 2),
    )
)


@dataclass(frozen=True)
class DepthInstanceProposal:
    mask: np.ndarray
    centroid_camera_m: tuple[float, float, float]
    centroid_world_m: tuple[float, float, float]
    bbox_xywh: tuple[int, int, int, int]
    pixels: int
    # Robust 5--95 percentile size of the observed component in the world
    # frame.  Recovery callers use this to reject a hand/forearm or a large
    # table fragment before it can be fed to FoundationPose as an object mask.
    world_extent_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


def identical_scenario_state(elapsed_sec: float) -> dict[str, np.ndarray]:
    """Return hidden source poses; only the source/evaluator may call this."""

    phase_duration = 16.0
    bounded = min(max(0.0, float(elapsed_sec)), len(IDENTICAL_SOURCE_SPECS) * phase_duration - 1e-9)
    active_index = min(len(IDENTICAL_SOURCE_SPECS) - 1, int(bounded // phase_duration))
    phase_time = bounded - active_index * phase_duration
    poses = {
        spec.object_id: pose_matrix(spec.initial_position_m, (0.0, 0.0, 0.0, 1.0))
        for spec in IDENTICAL_SOURCE_SPECS
    }
    active = IDENTICAL_SOURCE_SPECS[active_index]
    poses[active.object_id] = interpolate_bottle_pose(active, phase_time)
    return poses


def identical_primitive_object_configs(
    object_ids: Sequence[str],
    *,
    include_table: bool = True,
) -> list[dict[str, Any]]:
    if len(object_ids) != len(IDENTICAL_SOURCE_SPECS):
        raise ValueError("exactly three identical-bottle object ids are required")
    configs: list[dict[str, Any]] = []
    if include_table:
        configs.append(
            {
                "type": "PrimitiveObject",
                "name": "validation_table",
                "category": "coffee_table",
                "primitive_type": "Cube",
                "scale": list(TABLE_SIZE_M),
                "rgba": [0.42, 0.25, 0.12, 1.0],
                "fixed_base": True,
                "visual_only": True,
                "include_default_states": False,
                "position": [0.0, 0.04, TABLE_CENTER_Z_M],
                "orientation": [0.0, 0.0, 0.0, 1.0],
            }
        )
    for object_id, source_spec in zip(object_ids, IDENTICAL_SOURCE_SPECS):
        root = pose_matrix(source_spec.initial_position_m, (0.0, 0.0, 0.0, 1.0))
        for part in BOTTLE_PARTS:
            transform = bottle_part_world_pose(root, part)
            position, quaternion = pose_components(transform)
            color = [
                min(1.0, channel / 255.0 * part.color_scale)
                for channel in IDENTICAL_COLOR_RGB
            ]
            value: dict[str, Any] = {
                "type": "PrimitiveObject",
                "name": f"{object_id}_{part.suffix}",
                "category": IDENTICAL_SEMANTIC_CLASS,
                "primitive_type": part.primitive_type,
                "rgba": [*color, 1.0],
                "fixed_base": True,
                "visual_only": True,
                "include_default_states": False,
                "position": position,
                "orientation": quaternion,
            }
            if part.radius_m is not None:
                value["radius"] = part.radius_m
            if part.height_m is not None:
                value["height"] = part.height_m
            if part.scale_m is not None:
                value["scale"] = list(part.scale_m)
            configs.append(value)
    return configs


def create_identical_registration_mesh(output_dir: str | Path) -> Path:
    import trimesh

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "identical_bottle.obj"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite mesh: {path}")
    pieces = []
    for part in BOTTLE_PARTS:
        if part.primitive_type == "Cylinder":
            mesh = trimesh.creation.cylinder(
                radius=float(part.radius_m), height=float(part.height_m), sections=64
            )
        elif part.primitive_type == "Cube":
            mesh = trimesh.creation.box(extents=np.asarray(part.scale_m, dtype=np.float64))
        else:
            raise ValueError(part.primitive_type)
        mesh.apply_transform(pose_matrix(part.local_position_m, part.local_quaternion_xyzw))
        rgb = np.asarray(IDENTICAL_COLOR_RGB, dtype=np.float64) * part.color_scale
        rgba = np.array([*np.clip(rgb, 0, 255).astype(np.uint8), 255], dtype=np.uint8)
        mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))
        pieces.append(mesh)
    combined = trimesh.util.concatenate(pieces)
    path.write_text(trimesh.exchange.obj.export_obj(combined, include_color=True), encoding="utf-8")
    metadata = {
        "schema_version": "dream/foundationpose-identical-assets/v1",
        "mesh": str(path),
        "asset_id": IDENTICAL_ASSET_ID,
        "semantic_class": IDENTICAL_SEMANTIC_CLASS,
        "extents_m": list(BOTTLE_EXTENTS_M),
        "all_instances_share_exact_asset": True,
        "temporary_metric_proxy": True,
    }
    (root / "assets.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def encode_identity_free_rgbd(
    header: dict[str, Any], rgb: np.ndarray, depth_m: np.ndarray
) -> list[bytes]:
    forbidden = {"active_object_id", "object_id", "world_T_object", "instance_mask"}
    present = forbidden.intersection(header)
    if present:
        raise ValueError(f"identity-free frame contains forbidden keys: {sorted(present)}")
    rgb_bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok_rgb, rgb_jpeg = cv2.imencode(".jpg", rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    depth_mm = np.rint(np.clip(np.asarray(depth_m), 0.0, 65.535) * 1000.0).astype(np.uint16)
    ok_depth, depth_png = cv2.imencode(".png", depth_mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not (ok_rgb and ok_depth):
        raise RuntimeError("failed to encode identity-free RGB-D frame")
    value = dict(header)
    value.update(
        {
            "schema_version": IDENTICAL_RGBD_SCHEMA_VERSION,
            "rgb_encoding": "jpeg_bgr_transport_rgb_decoded",
            "depth_encoding": "png_16UC1_mm_zero_invalid",
            "object_identity_in_payload": False,
            "object_pose_in_payload": False,
            "instance_mask_in_payload": False,
        }
    )
    return [
        json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8"),
        rgb_jpeg.tobytes(),
        depth_png.tobytes(),
    ]


def decode_identity_free_rgbd(parts: Sequence[bytes]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    if len(parts) != 3:
        raise ValueError(f"identity-free RGB-D message must have 3 parts, got {len(parts)}")
    header = json.loads(parts[0].decode("utf-8"))
    if header.get("schema_version") != IDENTICAL_RGBD_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema: {header.get('schema_version')}")
    forbidden = {"active_object_id", "object_id", "world_T_object", "instance_mask"}
    present = forbidden.intersection(header)
    if present:
        raise ValueError(f"received forbidden oracle fields: {sorted(present)}")
    rgb_bgr = cv2.imdecode(np.frombuffer(parts[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    depth_mm = cv2.imdecode(np.frombuffer(parts[2], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or depth_mm is None:
        raise ValueError("failed to decode identity-free RGB-D")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = depth_mm.astype(np.float32) * np.float32(0.001)
    depth[depth_mm == 0] = 0.0
    return header, rgb, depth


def depth_instance_proposals(
    depth_m: np.ndarray,
    camera_K: np.ndarray,
    world_T_camera: np.ndarray,
    *,
    min_pixels: int = 160,
    support_center_xy_m: Sequence[float] = (0.0, 0.04),
    support_size_xy_m: Sequence[float] = (TABLE_SIZE_M[0], TABLE_SIZE_M[1]),
    support_footprint_shape: str = "rectangle",
    support_radius_m: float | None = None,
    support_surface_z_m: float = TABLE_SURFACE_Z_M,
    maximum_height_above_support_m: float = 0.75,
) -> list[DepthInstanceProposal]:
    """Segment objects above a calibrated support surface without semantic labels.

    The default geometry preserves the original validation-table behaviour.
    Production callers should provide a surveyed support-surface description in
    the same frame as ``world_T_camera``; no object identity or object pose is
    consumed by this proposal stage.
    """

    depth = np.asarray(depth_m, dtype=np.float64)
    K = np.asarray(camera_K, dtype=np.float64)
    transform = np.asarray(world_T_camera, dtype=np.float64)
    center_xy = np.asarray(support_center_xy_m, dtype=np.float64)
    size_xy = np.asarray(support_size_xy_m, dtype=np.float64)
    if center_xy.shape != (2,) or size_xy.shape != (2,):
        raise ValueError("support center and size must each contain two values")
    if not np.isfinite(center_xy).all() or not np.isfinite(size_xy).all():
        raise ValueError("support center and size must be finite")
    if np.any(size_xy <= 0.0) or not np.isfinite(support_surface_z_m):
        raise ValueError("support size must be positive and support Z finite")
    if support_footprint_shape not in {"rectangle", "circle"}:
        raise ValueError(
            f"unsupported support footprint shape: {support_footprint_shape!r}"
        )
    radius = None if support_radius_m is None else float(support_radius_m)
    if support_footprint_shape == "circle" and (
        radius is None or not np.isfinite(radius) or radius <= 0.0
    ):
        raise ValueError("circular support requires a positive finite radius")
    if maximum_height_above_support_m <= 0.0:
        raise ValueError("maximum height above support must be positive")
    rows, cols = np.indices(depth.shape, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 4.0)
    x = (cols - K[0, 2]) * depth / K[0, 0]
    y = (rows - K[1, 2]) * depth / K[1, 1]
    camera_points = np.stack([x, y, depth], axis=-1)
    world_points = camera_points @ transform[:3, :3].T + transform[:3, 3]
    if support_footprint_shape == "circle":
        assert radius is not None
        footprint = (
            np.square(world_points[..., 0] - center_xy[0])
            + np.square(world_points[..., 1] - center_xy[1])
            <= np.square(radius + 0.05)
        )
    else:
        footprint = (
            (np.abs(world_points[..., 0] - center_xy[0]) <= size_xy[0] / 2.0 + 0.05)
            & (np.abs(world_points[..., 1] - center_xy[1]) <= size_xy[1] / 2.0 + 0.05)
        )
    support = (
        valid
        & footprint
        & (world_points[..., 2] >= support_surface_z_m + 0.012)
        & (
            world_points[..., 2]
            <= support_surface_z_m + maximum_height_above_support_m
        )
    )
    binary = support.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    proposals: list[DepthInstanceProposal] = []
    for label in range(1, count):
        pixels = int(stats[label, cv2.CC_STAT_AREA])
        if pixels < min_pixels:
            continue
        mask = labels == label
        original = mask & valid
        if np.count_nonzero(original) < min_pixels:
            continue
        camera_centroid = np.median(camera_points[original], axis=0)
        world_centroid = np.median(world_points[original], axis=0)
        world_extent = np.percentile(world_points[original], 95, axis=0) - np.percentile(
            world_points[original], 5, axis=0
        )
        proposals.append(
            DepthInstanceProposal(
                mask=mask,
                centroid_camera_m=tuple(camera_centroid.astype(float)),
                centroid_world_m=tuple(world_centroid.astype(float)),
                bbox_xywh=(
                    int(stats[label, cv2.CC_STAT_LEFT]),
                    int(stats[label, cv2.CC_STAT_TOP]),
                    int(stats[label, cv2.CC_STAT_WIDTH]),
                    int(stats[label, cv2.CC_STAT_HEIGHT]),
                ),
                pixels=pixels,
                world_extent_m=tuple(world_extent.astype(float)),
            )
        )
    return sorted(proposals, key=lambda item: item.centroid_world_m[0])


def bootstrap_track_assignment(
    proposals: Sequence[DepthInstanceProposal],
) -> dict[str, int]:
    if len(proposals) != len(TRACK_IDS):
        raise ValueError(f"expected {len(TRACK_IDS)} proposals, got {len(proposals)}")
    order = sorted(range(len(proposals)), key=lambda index: proposals[index].centroid_world_m[0])
    return dict(zip(TRACK_IDS, order))


def associate_tracks(
    predicted_positions_world: dict[str, Sequence[float]],
    proposals: Sequence[DepthInstanceProposal],
) -> tuple[dict[str, int], dict[str, float]]:
    if not predicted_positions_world or not proposals:
        return {}, {}
    track_ids = sorted(predicted_positions_world)
    predicted = np.asarray([predicted_positions_world[item] for item in track_ids], dtype=np.float64)
    detected = np.asarray([item.centroid_world_m for item in proposals], dtype=np.float64)
    costs = np.linalg.norm(predicted[:, None, :] - detected[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(costs)
    assignment = {track_ids[row]: int(col) for row, col in zip(rows, cols)}
    distances = {track_ids[row]: float(costs[row, col]) for row, col in zip(rows, cols)}
    return assignment, distances


__all__ = [
    "DepthInstanceProposal",
    "IDENTICAL_ASSET_ID",
    "IDENTICAL_COLOR_RGB",
    "IDENTICAL_ESTIMATE_SCHEMA_VERSION",
    "IDENTICAL_GROUND_TRUTH_SCHEMA_VERSION",
    "IDENTICAL_RGBD_SCHEMA_VERSION",
    "IDENTICAL_SEMANTIC_CLASS",
    "IDENTICAL_SOURCE_SPECS",
    "IDENTICAL_TWIN_ACK_SCHEMA_VERSION",
    "SOURCE_TRUTH_IDS",
    "TRACK_IDS",
    "associate_tracks",
    "bootstrap_track_assignment",
    "create_identical_registration_mesh",
    "decode_identity_free_rgbd",
    "depth_instance_proposals",
    "encode_identity_free_rgbd",
    "identical_primitive_object_configs",
    "identical_scenario_state",
]
