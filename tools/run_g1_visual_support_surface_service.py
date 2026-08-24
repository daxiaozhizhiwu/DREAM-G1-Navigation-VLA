#!/usr/bin/env python3
"""Continuously derive a table recovery surface from the live RGB-D scene graph."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_objects(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        values = payload.get("objects")
        if isinstance(values, list):
            return [item for item in values if isinstance(item, dict)]
        nodes = payload.get("nodes")
        if isinstance(nodes, dict):
            return [
                {"object_id": key, **value}
                for key, value in nodes.items()
                if isinstance(value, dict)
            ]
    return []


def latest_graph(root: Path) -> Path | None:
    candidates = [
        path
        for pattern in ("**/persistent_scene_objects.json", "**/scene_objects.json")
        for path in root.glob(pattern)
        if path.is_file()
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime_ns) if candidates else None


def unwrapped(value: dict[str, Any]) -> dict[str, Any]:
    latest = value.get("latest_object")
    return {**value, **latest} if isinstance(latest, dict) else value


def finite_vector(value: Any, length: int) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < length:
        return None
    try:
        result = [float(item) for item in value[:length]]
    except (TypeError, ValueError):
        return None
    return result if all(math.isfinite(item) for item in result) else None


def support_z(value: dict[str, Any]) -> float | None:
    evidence = value.get("evidence") if isinstance(value.get("evidence"), dict) else {}
    geometry = evidence.get("geometry_stats") if isinstance(evidence.get("geometry_stats"), dict) else {}
    direct_geometry = (
        value.get("geometry_stats")
        if isinstance(value.get("geometry_stats"), dict)
        else {}
    )
    for raw in (
        value.get("support_surface_z"),
        direct_geometry.get("support_surface_z"),
        evidence.get("support_surface_z"),
        geometry.get("support_surface_z"),
    ):
        try:
            result = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(result):
            return result
    return None


def table_candidate(
    objects: list[dict[str, Any]], object_id: str = ""
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for raw in objects:
        item = unwrapped(raw)
        if str(item.get("class_name") or "").strip().lower() != "table":
            continue
        candidate_id = str(
            item.get("persistent_id")
            or item.get("object_id")
            or item.get("id")
            or ""
        )
        if object_id and candidate_id != object_id:
            continue
        lower = finite_vector(item.get("bbox_min"), 3)
        upper = finite_vector(item.get("bbox_max"), 3)
        surface = support_z(item)
        if lower is None or upper is None or surface is None:
            continue
        if any(upper[index] <= lower[index] for index in range(3)):
            continue
        candidates.append(
            {
                **item,
                "bbox_min": lower,
                "bbox_max": upper,
                "support_surface_z": surface,
            }
        )
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda item: (
            int(item.get("num_points") or 0),
            float(item.get("confidence") or 0.0),
        ),
    )


def bbox_iou(left: list[float], right: list[float]) -> float:
    x0 = max(float(left[0]), float(right[0]))
    y0 = max(float(left[1]), float(right[1]))
    x1 = min(float(left[2]), float(right[2]))
    y1 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(
        0.0, float(left[3]) - float(left[1])
    )
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(
        0.0, float(right[3]) - float(right[1])
    )
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    rows, columns = np.nonzero(np.asarray(mask, dtype=bool))
    if rows.size == 0:
        return None
    return [
        float(columns.min()),
        float(rows.min()),
        float(columns.max() + 1),
        float(rows.max() + 1),
    ]


def active_target_id(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    return str(((value.get("target_object") or {}).get("object_id") or ""))


def latest_fine_capture(root: Path, target_id: str) -> Path | None:
    candidates: list[Path] = []
    for report in root.glob(
        "local_captures/*/local_relation_mllm/target_support_anchor_selection.json"
    ):
        capture = report.parents[1]
        goal = capture / "navigation_goal_latest.json"
        if target_id and active_target_id(goal) != target_id:
            continue
        candidates.append(capture)
    return (
        None
        if not candidates
        else max(
            candidates,
            key=lambda path: (
                path
                / "local_relation_mllm/target_support_anchor_selection.json"
            ).stat().st_mtime_ns,
        )
    )


def visual_support_payload(
    capture: Path,
    *,
    target_id: str,
    sequence: int,
    shape: str,
    maximum_height_m: float,
    minimum_pixels: int = 800,
) -> dict[str, Any]:
    """Back-project the VLM/SAM2-selected table into the fixed map frame."""

    relation = capture / "local_relation_mllm"
    selection_path = relation / "target_support_anchor_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("contract_passed") is not True:
        raise ValueError("target support visual contract did not pass")
    selected_id = str(selection.get("selected_object_id") or "")
    if target_id and selected_id != target_id:
        raise ValueError(
            f"fine support target mismatch: {selected_id!r} != {target_id!r}"
        )
    selected_bbox = finite_vector(selection.get("selected_bbox_xyxy"), 4)
    if selected_bbox is None:
        raise ValueError("selected support has no finite image bbox")
    depth = cv2.imread(str(capture / "depth.png"), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise ValueError("capture depth image is unavailable")
    intrinsics = np.asarray(np.load(capture / "intrinsics.npy"), dtype=np.float64)
    map_T_camera = np.asarray(np.load(capture / "camera_pose.npy"), dtype=np.float64)
    if intrinsics.shape != (3, 3) or map_T_camera.shape != (4, 4):
        raise ValueError("capture camera geometry has invalid shape")
    contact_uv: list[float] | None = None
    local_graph_path = relation / "local_scene_graph.json"
    if local_graph_path.is_file():
        local_graph = json.loads(local_graph_path.read_text(encoding="utf-8"))
        for item in local_graph.get("objects") or []:
            association = (
                ((item.get("attributes") or {}).get("target_support_association"))
                if isinstance(item, dict)
                else None
            )
            if (
                isinstance(association, dict)
                and str(association.get("support_object_id") or "") == selected_id
            ):
                contact_uv = finite_vector(association.get("contact_xy"), 2)
                if contact_uv is not None:
                    break
    mask_candidates: list[tuple[float, Path, np.ndarray]] = []
    for path in (relation / "sam2_masks").glob("*table*.png"):
        mask_image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask_image is None or mask_image.shape != depth.shape:
            continue
        mask = mask_image > 0
        bounds = mask_bbox(mask)
        if bounds is None:
            continue
        mask_candidates.append((bbox_iou(bounds, selected_bbox), path, mask))
    if not mask_candidates:
        raise ValueError("no SAM2 table mask matches the selected support")
    plane_candidates: list[
        tuple[float, float, Path, np.ndarray, int, float, float]
    ] = []
    for overlap, candidate_path, candidate_mask in mask_candidates:
        rows, columns = np.nonzero(candidate_mask & (depth > 0))
        if rows.size < minimum_pixels:
            continue
        contact_fraction = 1.0
        if contact_uv is not None:
            contact_column = int(round(contact_uv[0]))
            contact_row = int(round(contact_uv[1]))
            contact_patch = candidate_mask[
                max(0, contact_row):min(candidate_mask.shape[0], contact_row + 20),
                max(0, contact_column - 15):min(
                    candidate_mask.shape[1], contact_column + 16
                ),
            ]
            contact_fraction = (
                0.0 if contact_patch.size == 0 else float(contact_patch.mean())
            )
            if contact_fraction < 0.10:
                continue
        depth_m = depth[rows, columns].astype(np.float64) * 0.001
        valid = np.isfinite(depth_m) & (depth_m >= 0.20) & (depth_m <= 3.5)
        rows, columns, depth_m = rows[valid], columns[valid], depth_m[valid]
        camera_points = np.column_stack(
            (
                (columns - intrinsics[0, 2]) * depth_m / intrinsics[0, 0],
                (rows - intrinsics[1, 2]) * depth_m / intrinsics[1, 1],
                depth_m,
                np.ones_like(depth_m),
            )
        )
        map_points = (map_T_camera @ camera_points.T).T[:, :3]
        finite = np.isfinite(map_points).all(axis=1)
        map_points = map_points[finite]
        plausible = map_points[
            (map_points[:, 2] >= 0.25) & (map_points[:, 2] <= 1.40)
        ]
        if plausible.shape[0] < minimum_pixels:
            continue
        lower_z = math.floor(float(plausible[:, 2].min()) / 0.015) * 0.015
        upper_z = (
            math.ceil(float(plausible[:, 2].max()) / 0.015) * 0.015 + 0.015
        )
        histogram, edges = np.histogram(
            plausible[:, 2],
            bins=np.arange(lower_z, upper_z + 1.0e-9, 0.015),
        )
        band_index = int(np.argmax(histogram))
        band_center = 0.5 * (edges[band_index] + edges[band_index + 1])
        tabletop_points = plausible[
            np.abs(plausible[:, 2] - band_center) <= 0.025
        ]
        if tabletop_points.shape[0] < minimum_pixels:
            continue
        plane_fraction = float(tabletop_points.shape[0] / plausible.shape[0])
        # Geometry quality outranks 2-D bbox overlap: GroundingDINO can return
        # a broad wall/background box with excellent IoU, whereas a real
        # tabletop supplies a dense horizontal metric-depth plane.
        score = float(
            tabletop_points.shape[0]
            * plane_fraction
            * (0.5 + min(1.0, overlap))
            * (0.5 + contact_fraction)
        )
        plane_candidates.append(
            (
                score,
                overlap,
                candidate_path,
                tabletop_points,
                int(plausible.shape[0]),
                plane_fraction,
                contact_fraction,
            )
        )
    if not plane_candidates:
        raise ValueError("no support mask contains a dense horizontal depth plane")
    (
        _score,
        overlap,
        mask_path,
        tabletop,
        valid_mask_depth_points,
        plane_fraction,
        contact_fraction,
    ) = max(plane_candidates, key=lambda item: item[0])
    lower = np.percentile(tabletop[:, :2], 2.0, axis=0)
    upper = np.percentile(tabletop[:, :2], 98.0, axis=0)
    extent = upper - lower
    if np.any(extent <= 0.10) or np.any(extent >= 2.5):
        raise ValueError(f"visual support XY extent is implausible: {extent}")
    center = 0.5 * (lower + upper)
    surface_z = float(np.median(tabletop[:, 2]))
    report: dict[str, Any] = {
        "schema_version": "dream/support-surface/v1",
        "surface_id": selected_id,
        "frame_id": "map",
        "readiness": "online_perception",
        "center_xy_m": center.astype(float).tolist(),
        "footprint_shape": shape,
        "size_xy_m": (extent * 1.10).astype(float).tolist(),
        "surface_z_m": surface_z,
        "maximum_height_above_support_m": float(maximum_height_m),
        "source": "vlm_sam2_depth_backprojection",
        "geometry_source": "target_specific_vlm_sam2_rgbd",
        "source_scene_graph": str(selection_path.resolve()),
        "source_object_id": selected_id,
        "source_num_points": int(tabletop.shape[0]),
        "source_confidence": float(
            ((selection.get("mllm_verification") or {}).get("confidence") or 0.0)
        ),
        "update_sequence": int(sequence),
        "updated_at_ns": time.time_ns(),
        "explicit_measurement_overrides": False,
        "real_world_calibration_claim": False,
        "target_specific": True,
        "capture_dir": str(capture.resolve()),
        "support_mask": str(mask_path.resolve()),
        "support_mask_bbox_iou": float(overlap),
        "support_plane_fraction": float(plane_fraction),
        "support_contact_uv": contact_uv,
        "support_contact_patch_fraction": float(contact_fraction),
        "valid_mask_depth_points": int(valid_mask_depth_points),
        "uncertainty": {
            "policy": (
                "VLM/SAM2-selected visible support plane; unobserved tabletop "
                "extent is not claimed"
            ),
            "xy_extent_asymmetry_m": float(abs(extent[0] - extent[1])),
        },
    }
    if shape == "circle":
        # A tabletop seen obliquely exposes only part of its far half. Match
        # the successful session-local visual policy with a bounded 10% span
        # expansion, rather than importing the coarse-map diameter.
        radius = float(0.55 * np.max(extent))
        report["radius_m"] = radius
        report["size_xy_m"] = [2.0 * radius, 2.0 * radius]
    return report


def surface_payload(
    table: dict[str, Any],
    *,
    graph_path: Path,
    sequence: int,
    shape: str,
    maximum_height_m: float,
) -> dict[str, Any]:
    lower = table["bbox_min"]
    upper = table["bbox_max"]
    center = [0.5 * (lower[0] + upper[0]), 0.5 * (lower[1] + upper[1])]
    size = [upper[0] - lower[0], upper[1] - lower[1]]
    object_id = str(
        table.get("persistent_id")
        or table.get("object_id")
        or table.get("id")
        or "online_table"
    )
    report: dict[str, Any] = {
        "schema_version": "dream/support-surface/v1",
        "surface_id": object_id,
        "frame_id": "map",
        "readiness": "online_perception",
        "center_xy_m": center,
        "footprint_shape": shape,
        "size_xy_m": size,
        "surface_z_m": float(table["support_surface_z"]),
        "maximum_height_above_support_m": float(maximum_height_m),
        "source": "continuously_updated_live_scene_graph",
        "geometry_source": "online_rgbd_semantic_scene_graph",
        "source_scene_graph": str(graph_path.resolve()),
        "source_object_id": object_id,
        "source_num_points": int(table.get("num_points") or 0),
        "source_confidence": float(table.get("confidence") or 0.0),
        "update_sequence": int(sequence),
        "updated_at_ns": time.time_ns(),
        "explicit_measurement_overrides": False,
        "real_world_calibration_claim": False,
        "uncertainty": {
            "xy_extent_asymmetry_m": abs(size[0] - size[1]),
            "policy": "re-estimate whenever the RGB-D semantic scene graph changes",
        },
    }
    if shape == "circle":
        radius = 0.25 * (size[0] + size[1])
        report["radius_m"] = radius
        report["size_xy_m"] = [2.0 * radius, 2.0 * radius]
    return report


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph-root", required=True, type=Path)
    parser.add_argument("--fine-inspection-root", type=Path)
    parser.add_argument("--target-goal", type=Path)
    parser.add_argument("--no-coarse-fallback", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--shape",
        choices=("auto", "circle", "rectangle"),
        default="auto",
    )
    parser.add_argument("--poll-sec", type=float, default=1.0)
    parser.add_argument("--maximum-height-above-support-m", type=float, default=0.50)
    parser.add_argument("--duration-sec", type=float, default=0.0)
    args = parser.parse_args()
    if args.poll_sec <= 0.0:
        parser.error("--poll-sec must be positive")
    if not 0.05 <= args.maximum_height_above_support_m <= 2.0:
        parser.error("maximum height must remain within [0.05, 2.0] m")
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    root = args.scene_graph_root.expanduser().resolve()
    fine_root = (
        None
        if args.fine_inspection_root is None
        else args.fine_inspection_root.expanduser().resolve()
    )
    target_goal = (
        None
        if args.target_goal is None
        else args.target_goal.expanduser().resolve()
    )
    output = args.output.expanduser().resolve()
    started = time.monotonic()
    last_token: tuple[str, int] | None = None
    sequence = 0
    while not stopped["value"]:
        if args.duration_sec > 0 and time.monotonic() - started >= args.duration_sec:
            break
        target_id = active_target_id(target_goal)
        resolved_shape = (
            "circle"
            if args.shape == "auto" and target_id == "table_2"
            else "rectangle"
            if args.shape == "auto"
            else args.shape
        )
        fine_capture = (
            None
            if fine_root is None or not target_id
            else latest_fine_capture(fine_root, target_id)
        )
        if fine_capture is not None:
            anchor = (
                fine_capture
                / "local_relation_mllm/target_support_anchor_selection.json"
            )
            token = (str(anchor), anchor.stat().st_mtime_ns)
            if token != last_token:
                sequence += 1
                atomic_json(
                    output,
                    visual_support_payload(
                        fine_capture,
                        target_id=target_id,
                        sequence=sequence,
                        shape=resolved_shape,
                        maximum_height_m=args.maximum_height_above_support_m,
                    ),
                )
                last_token = token
                print(
                    f"[support-surface] update={sequence} target={target_id} "
                    "source=vlm_sam2_depth_backprojection",
                    flush=True,
                )
            time.sleep(args.poll_sec)
            continue
        if args.no_coarse_fallback:
            time.sleep(args.poll_sec)
            continue
        graph = latest_graph(root)
        if graph is not None:
            token = (str(graph), graph.stat().st_mtime_ns)
            if token != last_token:
                table = table_candidate(load_objects(graph), target_id)
                if table is not None:
                    sequence += 1
                    atomic_json(
                        output,
                        surface_payload(
                            table,
                            graph_path=graph,
                            sequence=sequence,
                            shape=resolved_shape,
                            maximum_height_m=args.maximum_height_above_support_m,
                        ),
                    )
                    last_token = token
                    print(
                        f"[support-surface] update={sequence} table="
                        f"{json.loads(output.read_text(encoding='utf-8'))['surface_id']}",
                        flush=True,
                    )
        time.sleep(args.poll_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
