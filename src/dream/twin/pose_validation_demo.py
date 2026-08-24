"""Controlled RGB-D / 6D-pose / digital-twin validation scenario.

The source simulator owns ground truth.  Consumers only receive RGB-D, the
active-object mask, camera calibration, and estimator outputs.  Ground truth is
published on a separate endpoint and is used only by the offline evaluator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


RGBD_SCHEMA_VERSION = "dream/foundationpose-sim-rgbd/v1"
ESTIMATE_SCHEMA_VERSION = "dream/foundationpose-sim-estimate/v1"
GROUND_TRUTH_SCHEMA_VERSION = "dream/foundationpose-sim-ground-truth/v1"
TWIN_ACK_SCHEMA_VERSION = "dream/foundationpose-sim-twin-ack/v1"

TABLE_CENTER_Z_M = 0.70
TABLE_SIZE_M = (1.20, 0.82, 0.10)
TABLE_SURFACE_Z_M = TABLE_CENTER_Z_M + TABLE_SIZE_M[2] / 2.0
BOTTLE_ROOT_Z_M = TABLE_SURFACE_Z_M + 0.075
BOTTLE_EXTENTS_M = (0.086, 0.070, 0.225)
CAMERA_POSITION_M = (0.0, -1.35, 1.55)
CAMERA_TARGET_M = (0.0, 0.04, 0.82)
PHASE_DURATION_SEC = 16.0


@dataclass(frozen=True)
class BottleSpec:
    object_id: str
    semantic_class: str
    color_rgb: tuple[int, int, int]
    initial_position_m: tuple[float, float, float]
    motion_variant: int


BOTTLE_SPECS = (
    BottleSpec(
        "validation_bottle_red",
        "bottle_of_coke",
        (205, 42, 45),
        (-0.32, 0.04, BOTTLE_ROOT_Z_M),
        0,
    ),
    BottleSpec(
        "validation_bottle_green",
        "bottle_of_water",
        (44, 178, 82),
        (0.0, 0.04, BOTTLE_ROOT_Z_M),
        1,
    ),
    BottleSpec(
        "validation_bottle_blue",
        "bottle_of_soda",
        (45, 105, 210),
        (0.32, 0.04, BOTTLE_ROOT_Z_M),
        2,
    ),
)


@dataclass(frozen=True)
class BottlePart:
    suffix: str
    primitive_type: str
    local_position_m: tuple[float, float, float]
    local_quaternion_xyzw: tuple[float, float, float, float]
    radius_m: float | None = None
    height_m: float | None = None
    scale_m: tuple[float, float, float] | None = None
    color_scale: float = 1.0


BOTTLE_PARTS = (
    BottlePart("body", "Cylinder", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), radius_m=0.035, height_m=0.15),
    BottlePart("neck", "Cylinder", (0.0, 0.0, 0.1025), (0.0, 0.0, 0.0, 1.0), radius_m=0.021, height_m=0.055, color_scale=0.88),
    BottlePart("cap", "Cylinder", (0.0, 0.0, 0.1375), (0.0, 0.0, 0.0, 1.0), radius_m=0.023, height_m=0.015, color_scale=0.45),
    # The side tab intentionally breaks axial symmetry so roll / pitch / yaw
    # can all be evaluated in this controlled test.
    BottlePart("tab", "Cube", (0.039, 0.0, 0.025), (0.0, 0.0, 0.0, 1.0), scale_m=(0.016, 0.014, 0.052), color_scale=0.25),
)


def pose_matrix(
    position_m: Sequence[float], quaternion_xyzw: Sequence[float]
) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=np.float64)).as_matrix()
    result[:3, 3] = np.asarray(position_m, dtype=np.float64)
    return result


def pose_components(transform: np.ndarray) -> tuple[list[float], list[float]]:
    transform = np.asarray(transform, dtype=np.float64)
    return (
        transform[:3, 3].astype(float).tolist(),
        Rotation.from_matrix(transform[:3, :3]).as_quat().astype(float).tolist(),
    )


def world_T_camera_cv() -> np.ndarray:
    """Return the fixed OpenCV camera pose (x right, y down, z forward)."""

    position = np.asarray(CAMERA_POSITION_M, dtype=np.float64)
    target = np.asarray(CAMERA_TARGET_M, dtype=np.float64)
    forward = target - position
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.column_stack([right, down, forward])
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def camera_quaternion_opengl_xyzw() -> tuple[float, float, float, float]:
    cv_to_gl = np.diag([1.0, -1.0, -1.0])
    world_R_gl = world_T_camera_cv()[:3, :3] @ cv_to_gl
    return tuple(Rotation.from_matrix(world_R_gl).as_quat().astype(float))  # type: ignore[return-value]


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _variant_keyframes(spec: BottleSpec) -> list[tuple[float, np.ndarray, np.ndarray]]:
    initial = np.asarray(spec.initial_position_m, dtype=np.float64)
    if spec.motion_variant == 0:
        offsets = [
            (0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (3.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (5.0, (-0.02, 0.02, 0.34), (35.0, 12.0, 55.0)),
            (7.0, (0.25, 0.20, 0.28), (92.0, -28.0, 130.0)),
            (9.0, (-0.22, 0.24, 0.43), (168.0, 38.0, 218.0)),
            (11.0, (0.18, -0.16, 0.25), (255.0, -24.0, 305.0)),
            (13.5, (0.0, 0.0, 0.16), (342.0, 8.0, 350.0)),
            (15.0, (0.0, 0.0, 0.0), (360.0, 0.0, 360.0)),
            (16.0, (0.0, 0.0, 0.0), (360.0, 0.0, 360.0)),
        ]
    elif spec.motion_variant == 1:
        offsets = [
            (0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (3.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (5.0, (0.04, -0.03, 0.30), (-42.0, 40.0, -55.0)),
            (7.0, (-0.25, 0.18, 0.38), (-105.0, 72.0, -135.0)),
            (9.0, (0.22, 0.25, 0.31), (-175.0, 15.0, -220.0)),
            (11.0, (-0.18, -0.18, 0.44), (-248.0, -48.0, -300.0)),
            (13.5, (0.0, 0.0, 0.14), (-340.0, -8.0, -350.0)),
            (15.0, (0.0, 0.0, 0.0), (-360.0, 0.0, -360.0)),
            (16.0, (0.0, 0.0, 0.0), (-360.0, 0.0, -360.0)),
        ]
    else:
        offsets = [
            (0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (3.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (5.0, (-0.05, 0.04, 0.42), (18.0, -55.0, 65.0)),
            (7.0, (-0.28, -0.14, 0.30), (75.0, -118.0, 145.0)),
            (9.0, (0.24, 0.20, 0.47), (145.0, -172.0, 225.0)),
            (11.0, (-0.17, 0.27, 0.22), (230.0, -105.0, 310.0)),
            (13.5, (0.0, 0.0, 0.18), (335.0, -20.0, 350.0)),
            (15.0, (0.0, 0.0, 0.0), (360.0, 0.0, 360.0)),
            (16.0, (0.0, 0.0, 0.0), (360.0, 0.0, 360.0)),
        ]
    return [
        (
            stamp,
            initial + np.asarray(offset, dtype=np.float64),
            Rotation.from_euler("xyz", angles, degrees=True).as_quat(),
        )
        for stamp, offset, angles in offsets
    ]


def interpolate_bottle_pose(spec: BottleSpec, phase_time_sec: float) -> np.ndarray:
    keyframes = _variant_keyframes(spec)
    t = min(PHASE_DURATION_SEC, max(0.0, float(phase_time_sec)))
    for left, right in zip(keyframes, keyframes[1:]):
        if t <= right[0] + 1.0e-9:
            duration = right[0] - left[0]
            alpha = 0.0 if duration <= 0.0 else _smoothstep((t - left[0]) / duration)
            position = (1.0 - alpha) * left[1] + alpha * right[1]
            rotations = Rotation.from_quat(np.stack([left[2], right[2]], axis=0))
            quaternion = Slerp([0.0, 1.0], rotations)([alpha]).as_quat()[0]
            return pose_matrix(position, quaternion)
    return pose_matrix(keyframes[-1][1], keyframes[-1][2])


def scenario_state(elapsed_sec: float) -> tuple[BottleSpec, dict[str, np.ndarray], bool]:
    total_duration = len(BOTTLE_SPECS) * PHASE_DURATION_SEC
    finished = float(elapsed_sec) >= total_duration
    bounded = min(max(0.0, float(elapsed_sec)), total_duration - 1.0e-9)
    active_index = min(len(BOTTLE_SPECS) - 1, int(bounded // PHASE_DURATION_SEC))
    phase_time = bounded - active_index * PHASE_DURATION_SEC
    poses = {
        spec.object_id: pose_matrix(spec.initial_position_m, (0.0, 0.0, 0.0, 1.0))
        for spec in BOTTLE_SPECS
    }
    poses[BOTTLE_SPECS[active_index].object_id] = interpolate_bottle_pose(
        BOTTLE_SPECS[active_index], phase_time
    )
    return BOTTLE_SPECS[active_index], poses, finished


def bottle_part_world_pose(root_pose: np.ndarray, part: BottlePart) -> np.ndarray:
    return np.asarray(root_pose, dtype=np.float64) @ pose_matrix(
        part.local_position_m, part.local_quaternion_xyzw
    )


def primitive_object_configs(*, include_table: bool = True) -> list[dict[str, Any]]:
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
    for spec in BOTTLE_SPECS:
        root = pose_matrix(spec.initial_position_m, (0.0, 0.0, 0.0, 1.0))
        for part in BOTTLE_PARTS:
            transform = bottle_part_world_pose(root, part)
            position, quaternion = pose_components(transform)
            color = [min(1.0, channel / 255.0 * part.color_scale) for channel in spec.color_rgb]
            value: dict[str, Any] = {
                "type": "PrimitiveObject",
                "name": f"{spec.object_id}_{part.suffix}",
                "category": spec.semantic_class,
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


def create_registration_meshes(output_dir: str | Path) -> dict[str, Path]:
    """Create deterministic, metric OBJ meshes matching the source primitives."""

    import trimesh

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for spec in BOTTLE_SPECS:
        pieces = []
        for part in BOTTLE_PARTS:
            if part.primitive_type == "Cylinder":
                mesh = trimesh.creation.cylinder(
                    radius=float(part.radius_m), height=float(part.height_m), sections=64
                )
            elif part.primitive_type == "Cube":
                mesh = trimesh.creation.box(extents=np.asarray(part.scale_m, dtype=np.float64))
            else:
                raise ValueError(f"unsupported validation primitive: {part.primitive_type}")
            local = pose_matrix(part.local_position_m, part.local_quaternion_xyzw)
            mesh.apply_transform(local)
            rgb = np.asarray(spec.color_rgb, dtype=np.float64) * part.color_scale
            rgba = np.array([*np.clip(rgb, 0, 255).astype(np.uint8), 255], dtype=np.uint8)
            mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))
            pieces.append(mesh)
        combined = trimesh.util.concatenate(pieces)
        path = root / f"{spec.object_id}.obj"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite registration mesh: {path}")
        path.write_text(
            trimesh.exchange.obj.export_obj(combined, include_color=True), encoding="utf-8"
        )
        result[spec.object_id] = path
    metadata = {
        "schema_version": "dream/foundationpose-sim-assets/v1",
        "asset_scope": "temporary_metric_sim_validation_not_production",
        "coordinate_frame": "object root; +Z bottle axis; metres",
        "objects": {
            spec.object_id: {
                "mesh": str(result[spec.object_id]),
                "semantic_class": spec.semantic_class,
                "canonical_extents_m": list(BOTTLE_EXTENTS_M),
            }
            for spec in BOTTLE_SPECS
        },
    }
    (root / "assets.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def encode_rgbd_parts(
    header: dict[str, Any], rgb: np.ndarray, depth_m: np.ndarray, mask: np.ndarray
) -> list[bytes]:
    rgb_bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok_rgb, rgb_jpeg = cv2.imencode(".jpg", rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    depth_mm = np.rint(np.clip(np.asarray(depth_m), 0.0, 65.535) * 1000.0).astype(np.uint16)
    ok_depth, depth_png = cv2.imencode(".png", depth_mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    ok_mask, mask_png = cv2.imencode(".png", (np.asarray(mask) > 0).astype(np.uint8) * 255)
    if not (ok_rgb and ok_depth and ok_mask):
        raise RuntimeError("failed to encode RGB-D validation frame")
    encoded_header = dict(header)
    encoded_header["schema_version"] = RGBD_SCHEMA_VERSION
    encoded_header["depth_encoding"] = "png_16UC1_mm_zero_invalid"
    encoded_header["rgb_encoding"] = "jpeg_bgr_transport_rgb_decoded"
    encoded_header["mask_encoding"] = "png_mono8"
    return [
        json.dumps(encoded_header, separators=(",", ":"), sort_keys=True).encode("utf-8"),
        rgb_jpeg.tobytes(),
        depth_png.tobytes(),
        mask_png.tobytes(),
    ]


def decode_rgbd_parts(parts: Sequence[bytes]) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    if len(parts) != 4:
        raise ValueError(f"RGB-D message must have four parts, got {len(parts)}")
    header = json.loads(parts[0].decode("utf-8"))
    if header.get("schema_version") != RGBD_SCHEMA_VERSION:
        raise ValueError(f"unsupported RGB-D schema: {header.get('schema_version')}")
    rgb_bgr = cv2.imdecode(np.frombuffer(parts[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    depth_mm = cv2.imdecode(np.frombuffer(parts[2], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    mask_u8 = cv2.imdecode(np.frombuffer(parts[3], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if rgb_bgr is None or depth_mm is None or mask_u8 is None:
        raise ValueError("failed to decode RGB-D message")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = depth_mm.astype(np.float32) * np.float32(0.001)
    depth[depth_mm == 0] = 0.0
    return header, rgb, depth, mask_u8 > 0


def angular_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.asarray(left)[:3, :3].T @ np.asarray(right)[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


__all__ = [
    "BOTTLE_EXTENTS_M",
    "BOTTLE_PARTS",
    "BOTTLE_SPECS",
    "CAMERA_POSITION_M",
    "CAMERA_TARGET_M",
    "ESTIMATE_SCHEMA_VERSION",
    "GROUND_TRUTH_SCHEMA_VERSION",
    "PHASE_DURATION_SEC",
    "RGBD_SCHEMA_VERSION",
    "TABLE_CENTER_Z_M",
    "TABLE_SIZE_M",
    "TWIN_ACK_SCHEMA_VERSION",
    "angular_error_deg",
    "bottle_part_world_pose",
    "camera_quaternion_opengl_xyzw",
    "create_registration_meshes",
    "decode_rgbd_parts",
    "encode_rgbd_parts",
    "interpolate_bottle_pose",
    "pose_components",
    "pose_matrix",
    "primitive_object_configs",
    "scenario_state",
    "world_T_camera_cv",
]
