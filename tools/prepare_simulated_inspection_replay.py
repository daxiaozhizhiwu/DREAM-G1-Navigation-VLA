#!/usr/bin/env python3
"""Prepare a simulation frame for the real fine-grained inspection pipeline.

The selected frame comes only from a predicted fixture's source observations.
No simulator category, pose, AABB, segmentation or relation ground truth is
read by this adapter.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def object_records(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("objects"), list):
        return [item for item in payload["objects"] if isinstance(item, dict)]
    return []


def select_target(
    records: list[dict[str, Any]], target_id: str, target_class: str
) -> dict[str, Any]:
    candidates = [item for item in records if item.get("source_obs_ids")]
    if target_id:
        candidates = [item for item in candidates if str(item.get("object_id")) == target_id]
    if target_class:
        candidates = [
            item for item in candidates if str(item.get("class_name", "")).lower() == target_class.lower()
        ]
    if not candidates:
        raise RuntimeError("no predicted fixture with source observations matches the request")
    return max(candidates, key=lambda item: (float(item.get("confidence") or 0.0), int(item.get("num_points") or 0)))


def bbox_corners(record: dict[str, Any]) -> np.ndarray:
    lower = np.asarray(record.get("bbox_min"), dtype=np.float64)
    upper = np.asarray(record.get("bbox_max"), dtype=np.float64)
    if lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("target fixture has no valid 3D bounding box")
    return np.asarray(
        [[x, y, z, 1.0] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])],
        dtype=np.float64,
    )


def projection_from_bbox(
    bbox_xyxy: Any,
    *,
    width: int,
    height: int,
    projection_source: str,
) -> dict[str, Any] | None:
    """Summarize a projected target box and its image-space center.

    Active capture producers already project the exact online fixture used to
    choose a burst frame.  Keeping this helper independent of 3D reprojection
    lets the replay adapter preserve that immutable producer evidence.
    """

    try:
        bbox = np.asarray(bbox_xyxy, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if bbox.size < 4 or not np.isfinite(bbox[:4]).all() or width <= 0 or height <= 0:
        return None
    left = float(np.clip(min(bbox[0], bbox[2]), 0.0, float(width)))
    right = float(np.clip(max(bbox[0], bbox[2]), 0.0, float(width)))
    top = float(np.clip(min(bbox[1], bbox[3]), 0.0, float(height)))
    bottom = float(np.clip(max(bbox[1], bbox[3]), 0.0, float(height)))
    visible_area = max(0.0, right - left) * max(0.0, bottom - top)
    if visible_area <= 0.0:
        return None
    center_u = 0.5 * (left + right)
    center_v = 0.5 * (top + bottom)
    centrality = 1.0 - min(
        1.0,
        math.hypot(
            (center_u - width * 0.5) / max(width * 0.5, 1.0),
            (center_v - height * 0.5) / max(height * 0.5, 1.0),
        )
        / math.sqrt(2.0),
    )
    area_ratio = visible_area / float(width * height)
    return {
        "score": float(area_ratio * (0.5 + 0.5 * centrality)),
        "projected_area_ratio": float(area_ratio),
        "centrality": float(centrality),
        "projected_bbox_xyxy": [left, top, right, bottom],
        "projected_center_uv": [center_u, center_v],
        "projected_center_basis": "projected_bbox_midpoint",
        "projection_source": projection_source,
    }


def selected_burst_projection(capture_info: dict[str, Any]) -> dict[str, Any] | None:
    """Return the producer projection for the frame copied as ``rgb.png``."""

    try:
        selected_index = int(capture_info.get("selected_burst_index"))
    except (TypeError, ValueError):
        return None
    candidates = capture_info.get("candidates")
    if not isinstance(candidates, list):
        return None
    selected_candidate: dict[str, Any] | None = None
    for item in candidates:
        if not isinstance(item, dict):
            continue
        try:
            candidate_index = int(item.get("burst_index", -1))
        except (TypeError, ValueError):
            continue
        if candidate_index == selected_index:
            selected_candidate = item
            break
    if selected_candidate is None:
        return None
    resolution = capture_info.get("actual_resolution") or []
    try:
        width = int(selected_candidate.get("width") or resolution[0])
        height = int(selected_candidate.get("height") or resolution[1])
    except (IndexError, TypeError, ValueError):
        return None
    projection = projection_from_bbox(
        selected_candidate.get("projected_bbox_xyxy"),
        width=width,
        height=height,
        projection_source="producer_selected_burst_projection",
    )
    if projection is None:
        return None
    projection.update(
        {
            "producer_selected_burst_index": selected_index,
            "producer_candidate_width": width,
            "producer_candidate_height": height,
        }
    )
    return projection


def alternate_camera_sweep_contexts(
    capture_info: dict[str, Any],
    *,
    maximum: int = 2,
) -> list[dict[str, Any]]:
    """Expose contract-valid fixed-base camera angles as VLM context."""

    candidates = capture_info.get("candidates")
    if not isinstance(candidates, list):
        return []
    try:
        selected_index = int(capture_info.get("selected_burst_index"))
    except (TypeError, ValueError):
        selected_index = -1
    contexts: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        try:
            burst_index = int(item.get("burst_index", -1))
        except (TypeError, ValueError):
            continue
        if burst_index == selected_index:
            continue
        contract = item.get("support_view_contract") or {}
        rgb_path = Path(str(item.get("rgb_path") or "")).expanduser()
        bbox = item.get("projected_bbox_xyxy")
        if (
            not bool(contract.get("passed"))
            or not rgb_path.is_file()
            or not isinstance(bbox, list)
            or len(bbox) < 4
        ):
            continue
        contexts.append(
            {
                "candidate_id": str(
                    item.get("candidate_id") or f"burst_{burst_index}"
                ),
                "burst_index": burst_index,
                "yaw_offset_deg": float(item.get("yaw_offset_deg") or 0.0),
                "pitch_offset_deg": float(
                    item.get("pitch_offset_deg") or 0.0
                ),
                "rgb_path": str(rgb_path.resolve()),
                "projected_bbox_xyxy": [
                    float(value) for value in bbox[:4]
                ],
                "projected_surface_coverage": item.get(
                    "projected_surface_coverage"
                ),
                "projected_area_ratio": item.get("projected_area_ratio"),
                "depth_consistent_surface_ratio": item.get(
                    "depth_consistent_surface_ratio"
                ),
                "support_view_contract_passed": True,
                "fixed_base_position": True,
                "ground_truth_used": False,
                "rank_score": float(item.get("score") or 0.0),
            }
        )
    contexts.sort(
        key=lambda item: (
            -float(item["rank_score"]),
            abs(float(item["yaw_offset_deg"]))
            + abs(float(item["pitch_offset_deg"])),
            item["candidate_id"],
        )
    )
    return contexts[: max(0, int(maximum))]


def projected_target_score(
    *,
    pose_path: Path,
    intrinsics_path: Path,
    rgb_path: Path,
    target: dict[str, Any],
) -> dict[str, Any] | None:
    if not all(path.is_file() for path in (pose_path, intrinsics_path, rgb_path)):
        return None
    from PIL import Image

    with Image.open(rgb_path) as image:
        width, height = image.size
    world_to_camera = np.linalg.inv(np.load(pose_path).astype(np.float64))
    camera_points = (world_to_camera @ bbox_corners(target).T).T[:, :3]
    camera_points = camera_points[camera_points[:, 2] > 1e-4]
    if camera_points.size == 0:
        return None
    intrinsics = np.load(intrinsics_path).astype(np.float64)
    u = intrinsics[0, 0] * camera_points[:, 0] / camera_points[:, 2] + intrinsics[0, 2]
    v = intrinsics[1, 1] * camera_points[:, 1] / camera_points[:, 2] + intrinsics[1, 2]
    left, right = max(0.0, float(u.min())), min(float(width), float(u.max()))
    top, bottom = max(0.0, float(v.min())), min(float(height), float(v.max()))
    visible_area = max(0.0, right - left) * max(0.0, bottom - top)
    if visible_area <= 0:
        return None
    return projection_from_bbox(
        [left, top, right, bottom],
        width=width,
        height=height,
        projection_source="reprojected_final_fixture_geometry",
    )


def observation_score(mapping_dir: Path, obs_id: int, target: dict[str, Any]) -> dict[str, Any] | None:
    stem = f"{int(obs_id):06d}"
    result = projected_target_score(
        pose_path=mapping_dir / "camera_pose" / f"{stem}.npy",
        intrinsics_path=mapping_dir / "intrinsics" / f"{stem}.npy",
        rgb_path=mapping_dir / "rgb" / f"{stem}.png",
        target=target,
    )
    return {"obs_id": int(obs_id), **result} if result is not None else None


def capture_center(record: dict[str, Any]) -> np.ndarray | None:
    target = record.get("target_object") or {}
    center = np.asarray(target.get("center") or target.get("center_xy") or [], dtype=np.float64)
    return center[:2] if center.size >= 2 else None


def horizontal_bbox_overlap_over_smaller(
    first: dict[str, Any], second: dict[str, Any]
) -> float:
    """Return XY intersection divided by the smaller footprint area."""

    try:
        first_min = np.asarray(first.get("bbox_min") or [], dtype=np.float64)[:2]
        first_max = np.asarray(first.get("bbox_max") or [], dtype=np.float64)[:2]
        second_min = np.asarray(second.get("bbox_min") or [], dtype=np.float64)[:2]
        second_max = np.asarray(second.get("bbox_max") or [], dtype=np.float64)[:2]
        if any(value.shape != (2,) for value in (first_min, first_max, second_min, second_max)):
            return 0.0
        if not all(np.isfinite(value).all() for value in (first_min, first_max, second_min, second_max)):
            return 0.0
        first_extent = np.maximum(first_max - first_min, 0.0)
        second_extent = np.maximum(second_max - second_min, 0.0)
        first_area = float(np.prod(first_extent))
        second_area = float(np.prod(second_extent))
        smaller_area = min(first_area, second_area)
        if smaller_area <= 0.0:
            return 0.0
        intersection_extent = np.maximum(
            np.minimum(first_max, second_max) - np.maximum(first_min, second_min), 0.0
        )
        return float(np.prod(intersection_extent) / smaller_area)
    except (TypeError, ValueError):
        return 0.0


def active_capture_candidates(
    capture_root: Path,
    target: dict[str, Any],
    *,
    max_center_distance_m: float,
    min_width: int,
    min_height: int,
    require_support_view_contract: bool = False,
    required_capture_id: str = "",
    min_bbox_overlap_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    target_class = str(target.get("class_name") or "").strip().lower()
    target_center = np.asarray(target.get("center") or [], dtype=np.float64)
    target_center = target_center[:2] if target_center.size >= 2 else None
    candidates: list[dict[str, Any]] = []
    for info_path in sorted(capture_root.glob("*/capture_info.json")):
        try:
            info = load_json(info_path)
            capture_dir = info_path.parent
            capture_id = str(info.get("capture_id") or capture_dir.name)
            if required_capture_id and capture_id != required_capture_id:
                continue
            capture_target = info.get("target_object") or {}
            capture_class = str(capture_target.get("class_name") or "").strip().lower()
            if target_class and capture_class != target_class:
                continue
            actual_resolution = info.get("actual_resolution") or []
            if len(actual_resolution) < 2 or int(actual_resolution[0]) < min_width or int(actual_resolution[1]) < min_height:
                continue
            support_contract = info.get("support_view_contract") or {}
            if require_support_view_contract and not bool(support_contract.get("passed")):
                continue
            required = {
                "rgb": capture_dir / "rgb.png",
                "depth": capture_dir / "depth.png",
                "intrinsics": capture_dir / "intrinsics.npy",
                "camera_pose": capture_dir / "camera_pose.npy",
                "base_pose": capture_dir / "base_pose.npy",
            }
            if not all(path.is_file() for path in required.values()):
                continue
            candidate_center = capture_center(info)
            if target_center is None or candidate_center is None:
                continue
            center_distance = float(np.linalg.norm(target_center - candidate_center))
            bbox_overlap_ratio = horizontal_bbox_overlap_over_smaller(target, capture_target)
            capture_target_id = str(info.get("target_object_id") or "")
            final_target_id = str(target.get("object_id") or "")
            target_id_match = bool(capture_target_id and final_target_id and capture_target_id == final_target_id)
            # Online track IDs and final graph IDs are allocated by independent
            # extraction passes. Equal strings are therefore not sufficient
            # identity evidence. Require finite geometry and apply the same
            # gate to ID matches and non-ID matches alike.
            center_match = bool(
                np.isfinite(center_distance)
                and center_distance <= float(max_center_distance_m)
            )
            bbox_match = bool(bbox_overlap_ratio >= float(min_bbox_overlap_ratio))
            if not (center_match or bbox_match):
                continue
            reprojected_projection = projected_target_score(
                pose_path=required["camera_pose"],
                intrinsics_path=required["intrinsics"],
                rgb_path=required["rgb"],
                target=target,
            )
            producer_projection = selected_burst_projection(info)
            projection = producer_projection or reprojected_projection
            if projection is None:
                continue
            quality = float((info.get("selected_quality") or {}).get("score") or 0.0)
            rank_score = -min(center_distance, 10.0) + quality * 0.01
            candidates.append(
                {
                    **projection,
                    "selection_source": "active_arrival_highres_capture",
                    "capture_id": capture_id,
                    "capture_dir": str(capture_dir),
                    "source_frame": int(info.get("source_frame", -1)),
                    "actual_resolution": actual_resolution[:2],
                    "target_id_match": target_id_match,
                    "target_center_distance_m": None if not np.isfinite(center_distance) else center_distance,
                    "target_bbox_overlap_over_smaller": bbox_overlap_ratio,
                    "geometry_match_basis": (
                        "horizontal_bbox_overlap" if bbox_match else "center_distance"
                    ),
                    "capture_quality": info.get("selected_quality") or {},
                    "support_view_contract": support_contract,
                    "projection_audit": {
                        "selected_source": projection.get("projection_source"),
                        "producer_selected_burst_projection_available": bool(
                            producer_projection
                        ),
                        "producer_selected_burst_index": info.get(
                            "selected_burst_index"
                        ),
                        "reprojected_final_fixture_projection": (
                            reprojected_projection
                        ),
                    },
                    "rank_score": rank_score,
                    "paths": {name: str(path) for name, path in required.items()},
                    "camera_sweep_contexts": alternate_camera_sweep_contexts(
                        info,
                        maximum=2,
                    ),
                }
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
    return sorted(
        candidates,
        key=lambda item: (
            0 if item.get("geometry_match_basis") == "horizontal_bbox_overlap" else 1,
            -float(item.get("target_bbox_overlap_over_smaller") or 0.0),
            float(item["target_center_distance_m"]),
            -float(item["score"]),
            -float((item.get("capture_quality") or {}).get("score") or 0.0),
            str(item.get("capture_id") or ""),
        ),
    )


def copy_active_capture(selected: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=False)
    source_paths = selected["paths"]
    names = {
        "rgb_latest.png": "rgb",
        "depth_latest.png": "depth",
        "intrinsics_latest.npy": "intrinsics",
        "camera_pose_latest.npy": "camera_pose",
        "base_pose_latest.npy": "base_pose",
    }
    copied: dict[str, str] = {}
    for destination_name, source_name in names.items():
        destination = output_dir / destination_name
        shutil.copy2(source_paths[source_name], destination)
        copied[destination_name] = str(destination)
    return copied


def copy_frame(mapping_dir: Path, output_dir: Path, obs_id: int) -> dict[str, str]:
    stem = f"{obs_id:06d}"
    sources = {
        "rgb_latest.png": mapping_dir / "rgb" / f"{stem}.png",
        "depth_latest.png": mapping_dir / "depth" / f"{stem}.png",
        "intrinsics_latest.npy": mapping_dir / "intrinsics" / f"{stem}.npy",
        "camera_pose_latest.npy": mapping_dir / "camera_pose" / f"{stem}.npy",
        "base_pose_latest.npy": mapping_dir / "base_pose" / f"{stem}.npy",
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"selected observation is incomplete: {missing}")
    output_dir.mkdir(parents=True, exist_ok=False)
    copied: dict[str, str] = {}
    for name, source in sources.items():
        destination = output_dir / name
        shutil.copy2(source, destination)
        copied[name] = str(destination)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-dir", required=True)
    parser.add_argument("--scene-graph-dir", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--target-id", default="")
    parser.add_argument("--target-class", default="")
    parser.add_argument("--inspection-capture-root", default="")
    parser.add_argument("--capture-id", default="")
    parser.add_argument("--require-active-capture", action="store_true")
    parser.add_argument("--capture-match-max-center-distance-m", type=float, default=1.0)
    parser.add_argument("--capture-match-min-bbox-overlap-ratio", type=float, default=0.25)
    parser.add_argument("--min-capture-width", type=int, default=1920)
    parser.add_argument("--min-capture-height", type=int, default=1080)
    parser.add_argument("--require-support-view-contract", action="store_true")
    args = parser.parse_args()

    mapping_dir = Path(args.mapping_dir).expanduser().resolve()
    graph_dir = Path(args.scene_graph_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else mapping_dir.parent / "07_incremental_runs" / datetime.now().strftime("inspection_replay_%Y%m%d_%H%M%S")
    )
    records = object_records(graph_dir / "scene_objects.json")
    target = select_target(records, args.target_id, args.target_class)
    active_candidates: list[dict[str, Any]] = []
    if args.inspection_capture_root:
        active_candidates = active_capture_candidates(
            Path(args.inspection_capture_root).expanduser().resolve(),
            target,
            max_center_distance_m=args.capture_match_max_center_distance_m,
            min_width=args.min_capture_width,
            min_height=args.min_capture_height,
            require_support_view_contract=args.require_support_view_contract,
            required_capture_id=args.capture_id,
            min_bbox_overlap_ratio=args.capture_match_min_bbox_overlap_ratio,
        )
    if active_candidates:
        selected = active_candidates[0]
        copied = copy_active_capture(selected, output_dir)
        scored = active_candidates
        selected_obs_id = int(selected["source_frame"])
        selection_source = "active_arrival_highres_capture"
    else:
        if args.require_active_capture:
            raise RuntimeError(
                "no matching active high-resolution arrival capture; "
                "the fixture was not reached, capture failed, or resolution is below the requirement"
            )
        scored = [
            result
            for obs_id in target.get("source_obs_ids", [])
            if (result := observation_score(mapping_dir, int(obs_id), target)) is not None
        ]
        if not scored:
            raise RuntimeError("none of the target's predicted source observations can be projected")
        selected = max(scored, key=lambda item: item["score"])
        copied = copy_frame(mapping_dir, output_dir, int(selected["obs_id"]))
        selected_obs_id = int(selected["obs_id"])
        selection_source = "predicted_scene_graph_source_observation_fallback"

    base_pose = np.load(output_dir / "base_pose_latest.npy").astype(np.float64)
    robot_xyt = [
        float(base_pose[0, 3]),
        float(base_pose[1, 3]),
        float(math.atan2(base_pose[1, 0], base_pose[0, 0])),
    ]
    object_id = str(target.get("object_id"))
    target_payload = {
        "object_id": object_id,
        "class_name": target.get("class_name"),
        "state": target.get("state", "active"),
        "center_xy": list(target.get("center", [0.0, 0.0]))[:2],
    }
    arrival = {
        "known": True,
        "arrived": True,
        "distance_m": 0.0,
        "yaw_error_deg": 0.0,
        "distance_threshold_m": 1.0,
        "yaw_threshold_deg": 180.0,
        "reason": "simulation_active_arrival_capture" if active_candidates else "simulation_replay_fallback",
    }
    nav_goal = {
        "ok": True,
        "mode": "inspect_support_object",
        "priority": 100,
        "reason": selection_source,
        "obs_id": selected_obs_id,
        "goal_xyt": robot_xyt,
        "target_object": target_payload,
        "arrival": arrival,
        "queue_size": 1,
        "navigation_queue": [{**target_payload, "goal_xyt": robot_xyt, "arrival": arrival}],
        "source": selection_source,
    }
    nav_map = {
        "robot_xyt": robot_xyt,
        "obs_id": selected_obs_id,
        "source": selection_source,
    }
    queue = {"selected": nav_goal, "queue": nav_goal["navigation_queue"]}
    for name, payload in (
        ("navigation_goal_latest.json", nav_goal),
        ("nav_map_latest.json", nav_map),
        ("inspection_goal_queue_latest.json", queue),
    ):
        (output_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "ok": True,
        "output_dir": str(output_dir),
        "target": target_payload,
        "selected_observation": selected,
        "camera_sweep_contexts": (
            selected.get("camera_sweep_contexts") or []
        ),
        "candidate_observations": scored,
        "selection_source": selection_source,
        "copied": copied,
        "ground_truth_used": False,
    }
    (output_dir / "simulation_inspection_replay.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
