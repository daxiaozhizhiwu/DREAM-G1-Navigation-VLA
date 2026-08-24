"""Read-only helpers for the S2 shadow-mode Rerun dashboard.

This module deliberately has no ROS dependency.  The live entry point in
``tools/s2_shadow_live_rerun.py`` owns subscriptions only; projection,
display-state validation, and rendering live here so their safety properties
can be tested without a robot.

The S2 camera currently provides sparse aligned depth.  Missing depth remains
missing: these helpers never complete, interpolate, or otherwise invent
geometry.  Likewise, an absent semantic adapter produces an explicitly empty
authoritative graph rather than synthetic fixture nodes.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml


EMPTY_GRAPH_SCHEMA = "dream/s2-shadow-empty-relation-graph/v1"
SHADOW_DISPLAY_SCHEMA = "dream/s2-shadow-display-state/v1"


def _finite_vector(value: Any, length: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (length,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain {length} finite values")
    return vector


def quaternion_xyzw_matrix(value: Sequence[float]) -> np.ndarray:
    """Return a 3x3 rotation matrix for a normalized xyzw quaternion."""

    x, y, z, w = _finite_vector(value, 4, "quaternion_xyzw").tolist()
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not 0.99 <= norm <= 1.01:
        raise ValueError("quaternion must be normalized within one percent")
    x, y, z, w = (component / norm for component in (x, y, z, w))
    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * w),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def pose_matrix(
    position_xyz: Sequence[float],
    quaternion_xyzw: Sequence[float],
) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_xyzw_matrix(quaternion_xyzw)
    transform[:3, 3] = _finite_vector(position_xyz, 3, "position_xyz")
    return transform


@dataclass(frozen=True)
class DisplayExtrinsic:
    """Camera transform accepted for visualization only.

    ``physically_validated=False`` is permitted only after the caller supplies
    the explicit CLI acknowledgement.  It never changes the source YAML and
    the warning is propagated to every status panel.
    """

    matrix: np.ndarray
    source_path: Path
    physically_validated: bool
    calibration_id: str

    @property
    def warning(self) -> str:
        if self.physically_validated:
            return "physically validated"
        return (
            "UNVALIDATED DISPLAY ALIGNMENT ONLY; point cloud is not admissible "
            "as formal metric evidence"
        )


def load_display_extrinsic(
    path: str | Path,
    *,
    allow_unvalidated: bool = False,
) -> DisplayExtrinsic:
    """Load ``base_link -> camera_front_optical`` under a fail-closed policy."""

    source = Path(path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("extrinsic YAML must contain a mapping")
    if str(payload.get("parent_frame") or "") != "base_link":
        raise ValueError("display extrinsic parent_frame must be base_link")
    if str(payload.get("child_frame") or "") != "camera_front_optical":
        raise ValueError(
            "display extrinsic child_frame must be camera_front_optical"
        )
    validated = payload.get("physically_validated") is True
    if not validated and not allow_unvalidated:
        raise ValueError(
            "camera extrinsic is not physically validated; pass "
            "--allow-unvalidated-display-extrinsic only for a clearly labelled "
            "stationary shadow visualization"
        )
    matrix = pose_matrix(
        payload.get("translation_m"),
        payload.get("quaternion_xyzw"),
    )
    return DisplayExtrinsic(
        matrix=matrix,
        source_path=source,
        physically_validated=validated,
        calibration_id=str(payload.get("calibration_id") or "unknown"),
    )


def project_sparse_rgbd_to_map(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    map_from_camera: np.ndarray,
    *,
    min_depth_m: float = 0.10,
    max_depth_m: float = 5.50,
    max_points: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Back-project only measured RGB-D pixels into ``map``.

    The standardized S2 depth image uses metres and NaN for missing pixels.
    Zero is also rejected defensively.  No interpolation or completion occurs.
    """

    rgb_array = np.asarray(rgb)
    depth = np.asarray(depth_m, dtype=np.float32)
    k = np.asarray(intrinsics, dtype=np.float64)
    transform = np.asarray(map_from_camera, dtype=np.float64)
    if (
        rgb_array.ndim != 3
        or rgb_array.shape[2] != 3
        or rgb_array.dtype != np.uint8
    ):
        raise ValueError("rgb must be HxWx3 uint8 RGB")
    if depth.shape != rgb_array.shape[:2]:
        raise ValueError("depth shape must match RGB")
    if k.shape != (3, 3) or not np.all(np.isfinite(k)):
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    if (
        transform.shape != (4, 4)
        or not np.all(np.isfinite(transform))
        or not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    ):
        raise ValueError("map_from_camera must be a finite rigid 4x4 matrix")
    if not (0.0 < float(min_depth_m) < float(max_depth_m)):
        raise ValueError("depth bounds are invalid")
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("camera focal lengths must be positive")

    valid = (
        np.isfinite(depth)
        & (depth >= float(min_depth_m))
        & (depth <= float(max_depth_m))
    )
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            {
                "valid_pixels": 0,
                "total_pixels": int(depth.size),
                "coverage": 0.0,
                "sampled_points": 0,
            },
        )
    z = depth[rows, cols].astype(np.float64)
    optical = np.column_stack(
        (
            (cols.astype(np.float64) - cx) * z / fx,
            (rows.astype(np.float64) - cy) * z / fy,
            z,
            np.ones_like(z),
        )
    )
    points = (transform @ optical.T).T[:, :3]
    colors = rgb_array[rows, cols]
    if int(max_points) > 0 and points.shape[0] > int(max_points):
        # Deterministic, coverage-preserving sampling avoids introducing
        # frame-to-frame random shimmer in Rerun.
        indices = np.linspace(
            0,
            points.shape[0] - 1,
            num=int(max_points),
            dtype=np.int64,
        )
        points = points[indices]
        colors = colors[indices]
    return (
        np.ascontiguousarray(points, dtype=np.float32),
        np.ascontiguousarray(colors, dtype=np.uint8),
        {
            "valid_pixels": int(rows.size),
            "total_pixels": int(depth.size),
            "coverage": float(rows.size / max(1, depth.size)),
            "sampled_points": int(points.shape[0]),
        },
    )


class VoxelColorAccumulator:
    """Bounded display-only colored point accumulator."""

    def __init__(self, voxel_size_m: float = 0.04, max_points: int = 120_000):
        if float(voxel_size_m) <= 0.0:
            raise ValueError("voxel_size_m must be positive")
        if int(max_points) < 1:
            raise ValueError("max_points must be positive")
        self.voxel_size_m = float(voxel_size_m)
        self.max_points = int(max_points)
        self._voxels: OrderedDict[
            tuple[int, int, int], tuple[np.ndarray, np.ndarray]
        ] = OrderedDict()

    def update(self, points: np.ndarray, colors: np.ndarray) -> None:
        xyz = np.asarray(points, dtype=np.float32)
        rgb = np.asarray(colors, dtype=np.uint8)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
            raise ValueError("points and colors must both be Nx3")
        finite = np.all(np.isfinite(xyz), axis=1)
        xyz = xyz[finite]
        rgb = rgb[finite]
        keys = np.floor(xyz / self.voxel_size_m).astype(np.int64)
        for key_array, point, color in zip(keys, xyz, rgb):
            key = tuple(int(value) for value in key_array)
            self._voxels[key] = (point.copy(), color.copy())
            self._voxels.move_to_end(key)
        while len(self._voxels) > self.max_points:
            self._voxels.popitem(last=False)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._voxels:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint8),
            )
        values = list(self._voxels.values())
        return (
            np.stack([value[0] for value in values]).astype(np.float32),
            np.stack([value[1] for value in values]).astype(np.uint8),
        )

    def __len__(self) -> int:
        return len(self._voxels)

    def clear(self) -> None:
        self._voxels.clear()


def occupancy_grid_to_rgb(
    occupancy: np.ndarray,
    *,
    flip_vertical: bool = True,
) -> np.ndarray:
    """Render a ROS OccupancyGrid as an RGB image.

    Unknown is dark grey, free is light grey, intermediate cost is amber, and
    occupied is red.  This is visualization only and never changes planner
    data.
    """

    grid = np.asarray(occupancy)
    if grid.ndim != 2:
        raise ValueError("occupancy must be a 2D array")
    result = np.full((*grid.shape, 3), [42, 45, 52], dtype=np.uint8)
    free = grid == 0
    occupied = grid >= 65
    cost = (grid > 0) & ~occupied
    result[free] = [238, 238, 238]
    result[cost] = [244, 178, 62]
    result[occupied] = [235, 55, 55]
    return np.flipud(result).copy() if flip_vertical else result


def occupancy_world_layers(
    occupancy: np.ndarray,
    *,
    resolution_m: float,
    origin_xy: Sequence[float],
    origin_quaternion_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    max_free_points: int = 50_000,
    max_occupied_points: int = 50_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic free/occupied cell centres in the map frame."""

    grid = np.asarray(occupancy)
    if grid.ndim != 2:
        raise ValueError("occupancy must be a 2D array")
    if float(resolution_m) <= 0.0:
        raise ValueError("resolution_m must be positive")
    origin = _finite_vector(origin_xy, 2, "origin_xy")
    rotation = quaternion_xyzw_matrix(origin_quaternion_xyzw)[:2, :2]

    def points(mask: np.ndarray, z: float, limit: int) -> np.ndarray:
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        local_xy = np.column_stack(
            (
                (cols.astype(np.float64) + 0.5) * float(resolution_m),
                (rows.astype(np.float64) + 0.5) * float(resolution_m),
            )
        )
        world_xy = (rotation @ local_xy.T).T + origin
        output = np.column_stack(
            (world_xy, np.full(world_xy.shape[0], float(z)))
        )
        if int(limit) > 0 and output.shape[0] > int(limit):
            indices = np.linspace(
                0,
                output.shape[0] - 1,
                num=int(limit),
                dtype=np.int64,
            )
            output = output[indices]
        return np.ascontiguousarray(output, dtype=np.float32)

    return (
        points(grid == 0, -0.025, int(max_free_points)),
        points(grid >= 65, 0.025, int(max_occupied_points)),
    )


def empty_relation_graph(*, semantic_reason: str = "semantic_adapter_not_run") -> dict[str, Any]:
    return {
        "schema_version": EMPTY_GRAPH_SCHEMA,
        "authoritative_only": True,
        "ground_truth_used": False,
        "semantic_reason": str(semantic_reason),
        "root_id": "floor_0",
        "nodes": {
            "floor_0": {
                "node_id": "floor_0",
                "object_id": "floor_0",
                "class_name": "floor",
                "parent_id": None,
                "parent_relation": None,
                "authoritative": True,
            }
        },
        "edges": [],
    }


def _load_json_object(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"{path} contains no JSONL records")
        # A sender audit appends an ACK after the queue body.  Walk backwards
        # and select the latest record that still carries ``goals``.
        decoded_lines: list[dict[str, Any]] = []
        for line in lines:
            value = json.loads(
                line,
                parse_constant=lambda token: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON constant {token}")
                ),
            )
            if isinstance(value, dict):
                decoded_lines.append(value)
        payload = next(
            (
                value
                for value in reversed(decoded_lines)
                if isinstance(value.get("goals"), list)
            ),
            decoded_lines[-1] if decoded_lines else None,
        )
    else:
        payload = json.loads(
            text,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {token}")
            ),
        )
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return payload


def load_semantic_display_state(
    world_model_dir: str | Path | None,
) -> dict[str, Any]:
    """Load only auditable S2 world-model output for display.

    Missing files mean ``semantic_adapter_not_run``.  Malformed, GT-backed, or
    non-authoritative graph files are rejected rather than silently displayed.
    """

    if world_model_dir is None:
        return {
            "schema_version": SHADOW_DISPLAY_SCHEMA,
            "status": "not_run",
            "reason": "semantic_adapter_not_configured",
            "graph": empty_relation_graph(
                semantic_reason="semantic_adapter_not_configured"
            ),
            "queue": [],
            "source_dir": None,
        }
    directory = Path(world_model_dir).expanduser().resolve()
    graph_path = directory / "relation_graph_latest.json"
    queue_path = directory / "suggested_inspection_queue_latest.json"
    if not graph_path.is_file() and not queue_path.is_file():
        return {
            "schema_version": SHADOW_DISPLAY_SCHEMA,
            "status": "not_run",
            "reason": "world_model_outputs_not_written",
            "graph": empty_relation_graph(
                semantic_reason="world_model_outputs_not_written"
            ),
            "queue": [],
            "source_dir": str(directory),
        }
    if not graph_path.is_file() or not queue_path.is_file():
        raise ValueError("S2 world-model graph and queue must be present together")
    graph = _load_json_object(graph_path)
    queue_payload = _load_json_object(queue_path)
    if graph.get("ground_truth_used") is not False:
        raise ValueError("refusing graph without ground_truth_used=false")
    if graph.get("authoritative_only") is not True:
        raise ValueError("refusing non-authoritative relation graph")
    if queue_payload.get("ground_truth_used") is not False:
        raise ValueError("refusing queue without ground_truth_used=false")
    if queue_payload.get("advisory_only") is not True:
        raise ValueError("refusing queue that is not advisory_only")
    if queue_payload.get("motion_authorized") is not False:
        raise ValueError("refusing queue that authorizes motion")
    if queue_payload.get("contains_navigation_commands") is not False:
        raise ValueError("refusing queue that contains navigation commands")
    nodes = graph.get("nodes")
    items = queue_payload.get("items")
    if not isinstance(nodes, dict) or "floor_0" not in nodes:
        raise ValueError("relation graph must contain floor_0")
    if not isinstance(items, list) or not all(
        isinstance(item, dict) for item in items
    ):
        raise ValueError("inspection queue items must be a list of objects")
    authoritative_count = sum(
        1
        for node_id, node in nodes.items()
        if node_id != "floor_0"
        and isinstance(node, dict)
        and node.get("authoritative") is True
    )
    status = "authoritative" if authoritative_count else (
        "candidate" if items else "empty"
    )
    return {
        "schema_version": SHADOW_DISPLAY_SCHEMA,
        "status": status,
        "reason": "world_model_outputs_loaded",
        "graph": graph,
        "queue": [dict(item) for item in items],
        "source_dir": str(directory),
    }


def load_shadow_navigation_state(path: str | Path | None) -> dict[str, Any]:
    """Load a local dry-run navigation artifact without dispatch capability."""

    if path is None:
        return {
            "available": False,
            "shadow_only": True,
            "motion_authorized": False,
            "dispatch_enabled": False,
            "reason": "shadow_navigation_file_not_configured",
        }
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        return {
            "available": False,
            "shadow_only": True,
            "motion_authorized": False,
            "dispatch_enabled": False,
            "reason": "waiting_for_shadow_navigation_file",
            "source_path": str(source),
        }
    payload = _load_json_object(source)

    # Native S2 shadow-goal artifacts intentionally contain no execution
    # fields: the sink implementation is audit-only by construction.  Accept
    # either the two-field queue specification, the fully map-bound protocol
    # body, or a sender/sink JSONL record containing that body.
    native_goals = payload.get("goals")
    native_queue_spec = set(payload) == {"queue_sequence", "goals"}
    native_bound = (
        payload.get("shadow_only") is True
        and isinstance(native_goals, list)
        and str(payload.get("schema_version") or "")
        == "dream_s2_shadow_goal_queue/v1"
    )
    native_audit = (
        payload.get("shadow_only") is True
        and isinstance(native_goals, list)
        and str(payload.get("event") or "")
        in {"shadow_queue_send_attempt", "shadow_queue_materialized"}
    )
    if native_queue_spec or native_bound or native_audit:
        if not isinstance(payload.get("queue_sequence"), int) or isinstance(
            payload.get("queue_sequence"), bool
        ):
            raise ValueError("shadow queue_sequence must be an integer")
        if not isinstance(native_goals, list) or not native_goals:
            raise ValueError("shadow goals must be a non-empty list")
        normalized_goals: list[dict[str, Any]] = []
        for index, goal in enumerate(native_goals):
            if not isinstance(goal, Mapping):
                raise ValueError(f"shadow goals[{index}] must be an object")
            target = goal.get("target")
            if not isinstance(target, Mapping):
                raise ValueError(f"shadow goals[{index}].target must be an object")
            try:
                x = float(target["x"])
                y = float(target["y"])
                yaw = float(target["yaw"])
                priority = int(goal["priority"])
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"shadow goals[{index}] has invalid target/priority"
                ) from error
            if not all(math.isfinite(value) for value in (x, y, yaw)):
                raise ValueError(f"shadow goals[{index}] target is non-finite")
            normalized_goals.append(
                {
                    **dict(goal),
                    "target": {"x": x, "y": y, "yaw": yaw},
                    "priority": priority,
                }
            )
        active = max(
            enumerate(normalized_goals),
            key=lambda value: (int(value[1]["priority"]), -int(value[0])),
        )[1]
        target = active["target"]
        return {
            **payload,
            "available": True,
            "shadow_only": True,
            "motion_authorized": False,
            "dispatch_enabled": False,
            "sent_to_robot": False,
            "ground_truth_used": False,
            "mode": str(active.get("kind") or "unknown"),
            "goal_xyt": [
                float(target["x"]),
                float(target["y"]),
                float(target["yaw"]),
            ],
            "active_goal": active,
            "queue": normalized_goals,
            "binding_status": (
                "unbound_queue_spec"
                if native_queue_spec
                else "map_bound_shadow_protocol"
            ),
            "source_path": str(source),
        }

    if payload.get("ground_truth_used") is not False:
        raise ValueError(
            "generic shadow navigation state must declare ground_truth_used=false"
        )
    if payload.get("motion_authorized") is True:
        raise ValueError("refusing navigation state with motion_authorized=true")
    if payload.get("dispatch_enabled") is True:
        raise ValueError("refusing navigation state with dispatch_enabled=true")
    if payload.get("sent_to_robot") is True:
        raise ValueError("refusing navigation state marked sent_to_robot=true")
    mode = str(payload.get("execution_mode") or "").strip().lower()
    shadow_only = payload.get("shadow_only") is True or mode in {
        "shadow",
        "dry_run",
        "preview",
    }
    if not shadow_only:
        raise ValueError(
            "navigation state must explicitly declare shadow_only=true or "
            "execution_mode=shadow/dry_run/preview"
        )
    return {
        **payload,
        "available": True,
        "shadow_only": True,
        "motion_authorized": False,
        "dispatch_enabled": False,
        "source_path": str(source),
    }


def _display_nodes(graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    nodes = graph.get("nodes")
    if not isinstance(nodes, Mapping):
        return []
    result: list[dict[str, Any]] = []
    for node_id, node in nodes.items():
        if str(node_id) == "floor_0" or not isinstance(node, Mapping):
            continue
        if node.get("authoritative") is not True:
            continue
        result.append(
            {
                "id": str(node.get("object_id") or node_id),
                "class_name": str(node.get("class_name") or "fixture"),
                "parent_id": str(node.get("parent_id") or "floor_0"),
                "relation": str(node.get("parent_relation") or "on"),
            }
        )
    return sorted(result, key=lambda item: (item["class_name"], item["id"]))


def render_relation_hierarchy(
    semantic_state: Mapping[str, Any],
    *,
    min_width: int = 960,
) -> np.ndarray:
    """Render floor, authoritative fixtures, and clearly separate candidates."""

    graph = semantic_state.get("graph")
    graph = graph if isinstance(graph, Mapping) else empty_relation_graph()
    fixtures = _display_nodes(graph)
    raw_queue = semantic_state.get("queue")
    candidates = (
        [dict(item) for item in raw_queue if isinstance(item, Mapping)]
        if isinstance(raw_queue, list)
        else []
    )
    count = max(1, len(fixtures), len(candidates))
    card_width = 230
    gap = 28
    margin = 45
    width = max(int(min_width), 2 * margin + count * card_width + (count - 1) * gap)
    height = 650 if candidates else 470
    canvas = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)
    cv2.putText(
        canvas,
        "S2 ONLINE OBJECT RELATION HIERARCHY",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (239, 242, 247),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "AUTHORITATIVE NODES ONLY; AMBER ITEMS ARE CANDIDATES, NOT GRAPH NODES",
        (30, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (155, 168, 185),
        1,
        cv2.LINE_AA,
    )

    root_w, root_h = 280, 82
    root_x = width // 2 - root_w // 2
    root_y = 92
    cv2.rectangle(
        canvas,
        (root_x, root_y),
        (root_x + root_w, root_y + root_h),
        (180, 180, 180),
        -1,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        canvas,
        (root_x, root_y),
        (root_x + root_w, root_y + root_h),
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "FLOOR",
        (root_x + 15, root_y + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (20, 24, 29),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "floor_0 | root",
        (root_x + 15, root_y + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (35, 40, 47),
        1,
        cv2.LINE_AA,
    )

    def x_positions(number: int) -> list[int]:
        total = number * card_width + max(0, number - 1) * gap
        start = (width - total) // 2
        return [start + index * (card_width + gap) for index in range(number)]

    fixture_y = 260
    root_center = (width // 2, root_y + root_h)
    for x, fixture in zip(x_positions(len(fixtures)), fixtures):
        centre_x = x + card_width // 2
        cv2.line(
            canvas,
            root_center,
            (centre_x, fixture_y),
            (172, 184, 199),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            fixture["relation"][:14],
            (centre_x + 5, fixture_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 229, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas,
            (x, fixture_y),
            (x + card_width, fixture_y + 86),
            (80, 174, 224),
            -1,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas,
            (x, fixture_y),
            (x + card_width, fixture_y + 86),
            (238, 241, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            fixture["class_name"][:24].upper(),
            (x + 12, fixture_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (20, 24, 30),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            fixture["id"][:28],
            (x + 12, fixture_y + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (35, 40, 48),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "AUTHORITATIVE",
            (x + 12, fixture_y + 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (40, 50, 62),
            1,
            cv2.LINE_AA,
        )

    if not fixtures:
        cv2.putText(
            canvas,
            "EMPTY AUTHORITATIVE GRAPH",
            (width // 2 - 205, 245),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (188, 196, 207),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"semantic status: {semantic_state.get('status', 'not_run')}",
            (width // 2 - 170, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (134, 150, 170),
            1,
            cv2.LINE_AA,
        )

    if candidates:
        candidate_y = 490
        cv2.putText(
            canvas,
            "NON-AUTHORITATIVE CANDIDATES / INSPECTION SUGGESTIONS",
            (30, candidate_y - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (91, 184, 246),
            1,
            cv2.LINE_AA,
        )
        for x, candidate in zip(x_positions(len(candidates)), candidates):
            cv2.rectangle(
                canvas,
                (x, candidate_y),
                (x + card_width, candidate_y + 90),
                (62, 93, 130),
                -1,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                canvas,
                (x, candidate_y),
                (x + card_width, candidate_y + 90),
                (70, 180, 245),
                2,
                cv2.LINE_AA,
            )
            label = str(candidate.get("class_name") or "candidate")[:24].upper()
            track_id = str(candidate.get("track_id") or "unassigned")[:27]
            seen = int(candidate.get("seen_checks", 0))
            required = int(candidate.get("required_confirmations", 0))
            cv2.putText(
                canvas,
                label,
                (x + 12, candidate_y + 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (240, 243, 248),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                track_id,
                (x + 12, candidate_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (220, 228, 238),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"CANDIDATE {seen}/{required} | NOT PUBLISHED",
                (x + 12, candidate_y + 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (194, 211, 229),
                1,
                cv2.LINE_AA,
            )
    return canvas


def navigation_queue_markdown(
    semantic_state: Mapping[str, Any],
    navigation_state: Mapping[str, Any],
) -> str:
    candidates = semantic_state.get("queue")
    candidates = candidates if isinstance(candidates, list) else []
    lines = [
        "# S2 DREAM navigation queue — SHADOW ONLY",
        "",
        "**No goal or velocity is published by this dashboard.**",
        "",
        "## Semantic state",
        "",
        f"- authoritative graph: `{semantic_state.get('status', 'not_run')}`",
        f"- advisory candidates: {len(candidates)}",
    ]
    if candidates:
        lines.extend(["", "## P100 advisory fixture checks", ""])
        for index, item in enumerate(candidates, start=1):
            lines.append(
                f"{index}. `{item.get('track_id', 'candidate')}` "
                f"({item.get('class_name', 'unknown')}) — "
                f"{int(item.get('seen_checks', 0))}/"
                f"{int(item.get('required_confirmations', 0))} confirmations; "
                "**not dispatched**"
            )
    else:
        lines.extend(
            [
                "",
                "## P100 advisory fixture checks",
                "",
                "- empty; semantic adapter has not produced a confirmed candidate",
            ]
        )

    lines.extend(["", "## Shadow navigation output", ""])
    if not navigation_state.get("available"):
        lines.append(f"- waiting: `{navigation_state.get('reason', 'unavailable')}`")
    else:
        mode = navigation_state.get("mode") or navigation_state.get(
            "selected_mode"
        ) or "unknown"
        goal = navigation_state.get("goal_xyt") or navigation_state.get("goal")
        lines.extend(
            [
                f"- mode: `{mode}`",
                f"- proposed goal: `{goal}`",
                "- dispatch: **disabled / not sent to S2**",
            ]
        )
        raw_queue = navigation_state.get("queue")
        if isinstance(raw_queue, list):
            lines.append(f"- shadow queue items: {len(raw_queue)}")
    return "\n".join(lines) + "\n"


def depth_colormap(depth_m: np.ndarray, max_depth_m: float = 5.5) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth_m must be 2D")
    valid = np.isfinite(depth) & (depth > 0.0)
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        depth[valid] / max(float(max_depth_m), 1e-6) * 255.0,
        1.0,
        255.0,
    ).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored_bgr[~valid] = [20, 20, 20]
    return colored_bgr[:, :, ::-1].copy()
