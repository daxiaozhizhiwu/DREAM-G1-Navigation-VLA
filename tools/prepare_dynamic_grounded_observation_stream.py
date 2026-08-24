#!/usr/bin/env python3
"""Build a GT-isolated per-frame dynamic RGB-D observation stream.

Unlike cumulative semantic-map clustering, this exporter detects each selected
RGB frame independently. SAM2 masks and measured depth provide map-frame 3D
geometry; ground truth is read only after the observation stream is complete to
construct the aligned evaluation timeline.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from build_local_image_relation_graph import (
    canonical_class_name,
    crop_with_optional_mask,
    detect_with_grounded_sam2,
)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def split_names(value: str) -> list[str]:
    return [canonical_class_name(item) for item in value.split(",") if item.strip()]


def selected_frames(episode: Path, requested: str) -> list[int]:
    if requested.strip():
        values = sorted({int(item) for item in requested.split(",") if item.strip()})
        if not values or min(values) < 0:
            raise ValueError("--frames must contain non-negative frame indices")
        return values
    sensor_config_path = episode / "01_capture" / "sim_sensor_config.json"
    if sensor_config_path.is_file():
        sensor_config = load_json(sensor_config_path)
        controlled = sensor_config.get("controlled_navigation") or {}
        source_path = Path(str(controlled.get("source_path") or "")).expanduser()
        if source_path.is_file():
            controlled_config = load_json(source_path)
            values = sorted(
                {int(item) for item in controlled_config.get("evaluation_frames") or []}
            )
            if values:
                return values
    values = []
    for path in sorted((episode / "02_mapping").glob("dynamic_candidates_frame_*.json")):
        values.append(int(load_json(path)["frame"]))
    if not values:
        raise FileNotFoundError("no dynamic candidate checkpoints were found")
    return sorted(set(values))


def frame_paths(episode: Path, frame: int) -> dict[str, Path]:
    stem = f"{frame:06d}"
    candidates = {
        "rgb": [episode / "01_capture" / "rgb" / f"{stem}.png"],
        "depth": [
            episode / "01_capture" / "depth_pro_results" / f"{stem}_depth.png",
            episode / "01_capture" / "depth" / f"{stem}.png",
        ],
        "intrinsics": [episode / "01_capture" / "intrinsics" / f"{stem}.npy"],
        "camera_pose": [episode / "01_capture" / "camera_pose" / f"{stem}.npy"],
    }
    result: dict[str, Path] = {}
    for key, options in candidates.items():
        path = next((item for item in options if item.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"missing {key} for frame {frame}: {options}")
        result[key] = path.resolve()
    return result


def mask_world_geometry(
    mask_path: Path | None,
    bbox_xyxy: list[float],
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    world_from_camera: np.ndarray,
    *,
    min_depth_points: int,
) -> dict[str, Any] | None:
    height, width = depth_m.shape
    mask = None
    if mask_path is not None and mask_path.is_file():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape != depth_m.shape:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    if mask is None:
        x1, y1, x2, y2 = bbox_xyxy
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[
            max(0, int(np.floor(y1))) : min(height, int(np.ceil(y2))),
            max(0, int(np.floor(x1))) : min(width, int(np.ceil(x2))),
        ] = 255
    valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > 0.05)
    rows, cols = np.where(valid)
    if rows.size < int(min_depth_points):
        return None
    # Subsample deterministically so large support masks remain inexpensive.
    if rows.size > 12000:
        indices = np.linspace(0, rows.size - 1, 12000, dtype=np.int64)
        rows, cols = rows[indices], cols[indices]
    z = depth_m[rows, cols].astype(np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    camera_points = np.stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z), axis=1)
    homogeneous = np.concatenate(
        (camera_points, np.ones((camera_points.shape[0], 1), dtype=np.float64)), axis=1
    )
    world_points = (world_from_camera @ homogeneous.T).T[:, :3]
    finite = np.all(np.isfinite(world_points), axis=1)
    world_points = world_points[finite]
    if world_points.shape[0] < int(min_depth_points):
        return None
    low = np.percentile(world_points, 2.0, axis=0)
    high = np.percentile(world_points, 98.0, axis=0)
    center = np.median(world_points, axis=0)
    return {
        "center": center.astype(float).tolist(),
        "bbox_min": low.astype(float).tolist(),
        "bbox_max": high.astype(float).tolist(),
        "valid_depth_points": int(world_points.shape[0]),
    }


def associate_support_tracks(
    supports: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    counters: dict[str, int],
    *,
    max_distance_m: float,
) -> None:
    pairs: list[tuple[float, int, int]] = []
    for support_index, support in enumerate(supports):
        center = np.asarray(support["center"], dtype=np.float64)
        for track_index, track in enumerate(tracks):
            if track["class_name"] != support["class_name"]:
                continue
            distance = float(np.linalg.norm(center[:2] - np.asarray(track["center"])[:2]))
            if distance <= float(max_distance_m):
                pairs.append((distance, support_index, track_index))
    used_supports: set[int] = set()
    used_tracks: set[int] = set()
    for _distance, support_index, track_index in sorted(pairs):
        if support_index in used_supports or track_index in used_tracks:
            continue
        supports[support_index]["object_id"] = tracks[track_index]["object_id"]
        tracks[track_index]["center"] = supports[support_index]["center"]
        used_supports.add(support_index)
        used_tracks.add(track_index)
    for index, support in enumerate(supports):
        if index in used_supports:
            continue
        label = support["class_name"].replace(" ", "_")
        counters[label] = counters.get(label, 0) + 1
        support["object_id"] = f"{label}_{counters[label]}"
        tracks.append(
            {
                "object_id": support["object_id"],
                "class_name": support["class_name"],
                "center": support["center"],
            }
        )


def assign_parent(observation: dict[str, Any], supports: list[dict[str, Any]]) -> bool:
    if not supports:
        observation.update(
            {"parent_id": "floor_0", "parent_class_name": "floor", "parent_relation": "on"}
        )
        return False
    center = np.asarray(observation["center"], dtype=np.float64)
    box = observation["bbox_xyxy"]
    bottom_x, bottom_y = (float(box[0] + box[2]) * 0.5, float(box[3]))
    ranked = []
    for support in supports:
        support_box = support["bbox_xyxy"]
        margin_x = max(8.0, 0.18 * (support_box[2] - support_box[0]))
        margin_y = max(12.0, 0.20 * (support_box[3] - support_box[1]))
        image_contact = (
            support_box[0] - margin_x <= bottom_x <= support_box[2] + margin_x
            and support_box[1] - margin_y <= bottom_y <= support_box[3] + margin_y
        )
        distance = float(
            np.linalg.norm(center[:2] - np.asarray(support["center"], dtype=np.float64)[:2])
        )
        ranked.append((0 if image_contact else 1, distance, support))
    contact_rank, distance, support = min(ranked, key=lambda item: (item[0], item[1]))
    if contact_rank > 0:
        observation.update(
            {"parent_id": "floor_0", "parent_class_name": "floor", "parent_relation": "on"}
        )
        return False
    observation.update(
        {
            "parent_id": support["object_id"],
            "parent_class_name": support["class_name"],
            "parent_relation": "on",
            "parent_assignment_source": "same_frame_grounded_support_geometry",
            "parent_support_top_z": float(support["bbox_max"][2]),
        }
    )
    return True


def support_geometry_rejection_reason(
    observation: dict[str, Any],
    *,
    planar_classes: set[str],
    min_vertical_extent_m: float,
    upright_center_clearance_m: float,
) -> str | None:
    """Reject masks that geometrically collapse into their supporting fixture.

    GroundingDINO can keep proposing the newly exposed table/cabinet texture
    after a small object disappears.  SAM2 + measured depth makes this failure
    auditable: the resulting 3D mask either has nearly zero thickness or, for
    an upright object, has its median point inside the support surface.  This
    sensor-derived check is class-policy based and does not consume simulator
    identities, event times, or ground-truth geometry.
    """

    bbox_min = np.asarray(observation.get("bbox_min"), dtype=np.float64).reshape(-1)
    bbox_max = np.asarray(observation.get("bbox_max"), dtype=np.float64).reshape(-1)
    center = np.asarray(observation.get("center"), dtype=np.float64).reshape(-1)
    if bbox_min.size < 3 or bbox_max.size < 3 or center.size < 3:
        return "invalid_3d_geometry"
    vertical_extent = float(bbox_max[2] - bbox_min[2])
    if not np.isfinite(vertical_extent) or vertical_extent < float(min_vertical_extent_m):
        return "degenerate_vertical_extent"
    label = canonical_class_name(observation.get("class_name"))
    support_top = observation.get("parent_support_top_z")
    if (
        label not in planar_classes
        and support_top is not None
        and float(center[2])
        < float(support_top) + float(upright_center_clearance_m)
    ):
        return "upright_center_inside_support"
    return None


def suppress_same_class_3d_duplicates(
    observations: list[dict[str, Any]], max_distance_m: float
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for observation in sorted(
        observations, key=lambda item: float(item.get("confidence", 0.0)), reverse=True
    ):
        center = np.asarray(observation["center"], dtype=np.float64)
        duplicate = any(
            item["class_name"] == observation["class_name"]
            and float(np.linalg.norm(center - np.asarray(item["center"], dtype=np.float64)))
            <= float(max_distance_m)
            for item in kept
        )
        if not duplicate:
            kept.append(observation)
    return kept


def sample_ground_truth(episode: Path, frames: list[int], output: Path) -> Path:
    gt_candidates = [
        episode / "04_ground_truth" / "dynamic_object_timeline.json",
        episode / "01_capture" / "ground_truth" / "dynamic_object_timeline.json",
    ]
    gt_path = next((path for path in gt_candidates if path.is_file()), None)
    if gt_path is None:
        raise FileNotFoundError("dynamic_object_timeline.json is missing")
    gt = load_json(gt_path)
    gt_by_frame = {int(item["frame"]): item for item in gt.get("frames") or []}
    sampled = []
    for frame in frames:
        source_frame = max(index for index in gt_by_frame if index <= frame)
        sampled.append({"frame": frame, "objects": gt_by_frame[source_frame].get("objects") or {}})
    destination = output / "dynamic_ground_truth_sampled.json"
    atomic_json(
        destination,
        {
            "schema_version": "pbd-ag/dynamic-object-timeline-sampled/v1",
            "source": str(gt_path),
            "frames": sampled,
        },
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--frames", default="")
    parser.add_argument("--dynamic-classes", default="water bottle,coffee cup,notebook,pen")
    parser.add_argument("--support-classes", default="desk,nightstand")
    parser.add_argument("--dovsg-root", type=Path, default=Path("/opt/dream-workspace/dovsg/DovSG"))
    parser.add_argument("--box-threshold", type=float, default=0.18)
    parser.add_argument("--text-threshold", type=float, default=0.15)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--min-depth-points", type=int, default=12)
    parser.add_argument("--support-association-distance-m", type=float, default=1.0)
    parser.add_argument("--same-class-merge-distance-m", type=float, default=0.10)
    parser.add_argument("--max-object-area-ratio", type=float, default=0.12)
    parser.add_argument("--min-object-vertical-extent-m", type=float, default=0.01)
    parser.add_argument("--upright-center-clearance-m", type=float, default=0.03)
    parser.add_argument("--planar-dynamic-classes", default="notebook,pen")
    parser.add_argument("--siglip-version", default="base", choices=("base", "so400m"))
    parser.add_argument(
        "--visual-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Encode each accepted SAM2 crop with SigLIP for appearance-aware tracking.",
    )
    parser.add_argument(
        "--require-support",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep dynamic objects only when they lie on a detected support region.",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    episode = args.episode_dir.expanduser().resolve()
    output = (
        args.output_dir
        or episode / "08_paper_baselines" / "dynamic_protocol_grounded"
    ).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    frames = selected_frames(episode, args.frames)
    dynamic_classes = split_names(args.dynamic_classes)
    support_classes = split_names(args.support_classes)
    planar_dynamic_classes = set(split_names(args.planar_dynamic_classes))
    all_classes = dynamic_classes + [item for item in support_classes if item not in dynamic_classes]
    paths_by_frame = {frame: frame_paths(episode, frame) for frame in frames}
    mask_dir = output / "masks"
    detections = detect_with_grounded_sam2(
        image_paths=[paths_by_frame[frame]["rgb"] for frame in frames],
        class_names=all_classes,
        dovsg_root=args.dovsg_root,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        nms_threshold=args.nms_iou,
        device=args.device,
        mask_output_dir=mask_dir,
    )
    detections_by_image: dict[Path, list[Any]] = {}
    for detection in detections:
        detections_by_image.setdefault(Path(detection.image_path).resolve(), []).append(detection)

    encoder = None
    if args.visual_features:
        from dream.perception.encoders.siglip_encoder import SiglipEncoder

        encoder = SiglipEncoder(version=args.siglip_version, device=args.device)

    batches = []
    support_tracks: list[dict[str, Any]] = []
    support_counters: dict[str, int] = {}
    raw_reports = []
    for frame in frames:
        paths = paths_by_frame[frame]
        depth = cv2.imread(str(paths["depth"]), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(paths["depth"])
        depth_m = depth.astype(np.float32) / 1000.0
        intrinsics = np.load(paths["intrinsics"]).astype(np.float64)
        camera_pose = np.load(paths["camera_pose"]).astype(np.float64)
        image = cv2.imread(str(paths["rgb"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(paths["rgb"])
        supports = []
        observations = []
        dropped = []
        for detection_index, detection in enumerate(detections_by_image.get(paths["rgb"], [])):
            label = canonical_class_name(detection.class_name)
            mask_value = detection.attributes.get("mask_path")
            geometry = mask_world_geometry(
                Path(mask_value) if mask_value else None,
                detection.bbox_xyxy,
                depth_m,
                intrinsics,
                camera_pose,
                min_depth_points=args.min_depth_points,
            )
            if geometry is None:
                dropped.append(
                    {
                        "class_name": label,
                        "confidence": float(detection.confidence),
                        "bbox_xyxy": detection.bbox_xyxy,
                        "reason": "insufficient_valid_mask_depth",
                    }
                )
                continue
            item = {
                **geometry,
                "class_name": label,
                "confidence": float(detection.confidence),
                "bbox_xyxy": [float(value) for value in detection.bbox_xyxy],
                "mask_path": str(mask_value) if mask_value else None,
                "source": "current_frame_groundingdino_sam2_depth",
            }
            if label in support_classes:
                supports.append(item)
            elif label in dynamic_classes:
                image_area = float(max(1, image.shape[0] * image.shape[1]))
                box = detection.bbox_xyxy
                area_ratio = max(0.0, float(box[2] - box[0])) * max(
                    0.0, float(box[3] - box[1])
                ) / image_area
                if args.max_object_area_ratio > 0 and area_ratio > args.max_object_area_ratio:
                    dropped.append(
                        {
                            "class_name": label,
                            "confidence": float(detection.confidence),
                            "bbox_xyxy": detection.bbox_xyxy,
                            "area_ratio": float(area_ratio),
                            "reason": "dynamic_box_too_large",
                        }
                    )
                    continue
                item["source_node_id"] = f"frame_{frame:06d}_proposal_{detection_index:04d}"
                if encoder is not None:
                    mask = None
                    if mask_value:
                        mask = cv2.imread(str(mask_value), cv2.IMREAD_GRAYSCALE)
                        if mask is not None:
                            mask = mask > 0
                    crop = crop_with_optional_mask(
                        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                        np.asarray(detection.bbox_xyxy, dtype=np.float64),
                        mask,
                        padding=8,
                    )
                    if crop.size:
                        feature = encoder.encode_image(crop).detach().cpu().numpy().reshape(-1)
                        item["visual_embedding"] = feature.astype(float).round(6).tolist()
                        item["visual_encoder"] = f"siglip-{args.siglip_version}"
                observations.append(item)
        associate_support_tracks(
            supports,
            support_tracks,
            support_counters,
            max_distance_m=args.support_association_distance_m,
        )
        parent_filtered = []
        for observation in observations:
            has_support = assign_parent(observation, supports)
            if args.require_support and not has_support:
                dropped.append(
                    {
                        "class_name": observation["class_name"],
                        "confidence": observation["confidence"],
                        "bbox_xyxy": observation["bbox_xyxy"],
                        "reason": "outside_detected_support_region",
                    }
                )
                continue
            rejection_reason = support_geometry_rejection_reason(
                observation,
                planar_classes=planar_dynamic_classes,
                min_vertical_extent_m=args.min_object_vertical_extent_m,
                upright_center_clearance_m=args.upright_center_clearance_m,
            )
            if rejection_reason is not None:
                dropped.append(
                    {
                        "class_name": observation["class_name"],
                        "confidence": observation["confidence"],
                        "bbox_xyxy": observation["bbox_xyxy"],
                        "bbox_min": observation["bbox_min"],
                        "bbox_max": observation["bbox_max"],
                        "center": observation["center"],
                        "parent_id": observation.get("parent_id"),
                        "parent_support_top_z": observation.get("parent_support_top_z"),
                        "reason": rejection_reason,
                    }
                )
                continue
            parent_filtered.append(observation)
        observations = suppress_same_class_3d_duplicates(
            parent_filtered, args.same_class_merge_distance_m
        )
        batch = {
            "frame": int(frame),
            "observations": observations,
            "visibility": {
                "image_size_wh": [int(image.shape[1]), int(image.shape[0])],
                "intrinsics": intrinsics.astype(float).tolist(),
                "world_from_camera": camera_pose.astype(float).tolist(),
                "depth_path": str(paths["depth"]),
                "depth_scale": 0.001,
                "min_depth_m": 0.05,
                "max_depth_m": float(np.nanmax(depth_m)) if depth_m.size else 0.0,
                "occlusion_tolerance_m": 0.12,
                "observed_support_ids": sorted(
                    str(item["object_id"]) for item in supports
                ),
            },
            "ground_truth_used": False,
        }
        batches.append(batch)
        raw_reports.append(
            {
                "frame": int(frame),
                "rgb_path": str(paths["rgb"]),
                "supports": supports,
                "observations": observations,
                "dropped": dropped,
            }
        )
        print(
            f"[dynamic-grounded] frame={frame:04d} supports={len(supports)} "
            f"objects={len(observations)} dropped={len(dropped)}"
        )

    stream = output / "dynamic_observations.jsonl"
    stream.write_text(
        "\n".join(json.dumps(batch, ensure_ascii=False) for batch in batches) + "\n",
        encoding="utf-8",
    )
    atomic_json(output / "detection_report.json", {"frames": raw_reports})
    sampled_gt = sample_ground_truth(episode, frames, output)
    manifest = {
        "schema_version": "pbd-ag/dynamic-grounded-protocol/v1",
        "ground_truth_exposed_to_algorithm": False,
        "observation_source": "independent_current_frame_groundingdino_sam2_rgbd",
        "observation_stream": str(stream),
        "sampled_ground_truth": str(sampled_gt),
        "frames": frames,
        "checkpoints": len(batches),
        "observations": sum(len(item["observations"]) for item in batches),
        "thresholds": {
            "box": float(args.box_threshold),
            "text": float(args.text_threshold),
            "nms_iou": float(args.nms_iou),
            "min_depth_points": int(args.min_depth_points),
            "same_class_merge_distance_m": float(args.same_class_merge_distance_m),
            "max_object_area_ratio": float(args.max_object_area_ratio),
            "min_object_vertical_extent_m": float(args.min_object_vertical_extent_m),
            "upright_center_clearance_m": float(args.upright_center_clearance_m),
            "planar_dynamic_classes": sorted(planar_dynamic_classes),
            "require_support": bool(args.require_support),
            "visual_features": bool(args.visual_features),
            "visual_encoder": f"siglip-{args.siglip_version}" if args.visual_features else None,
        },
        "dynamic_classes": dynamic_classes,
        "support_classes": support_classes,
    }
    atomic_json(output / "dynamic_protocol_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
