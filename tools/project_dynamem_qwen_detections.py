#!/usr/bin/env python3
"""Ground DynaMem's Qwen-selected images with GroundingDINO and RGB-D.

The official DynaMem mLLM path selects a relevant observation and then invokes
an open-vocabulary detector before depth back-projection.  This adapter mirrors
that second stage with an available pinned GroundingDINO checkpoint because the
isolated official environment does not contain its current YOLOE dependency.
It is an adapted backend and must not be reported as the official GPT-4o+YOLOE
configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def project_box_center(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    camera_pose: np.ndarray,
    box: np.ndarray,
    *,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[list[float] | None, int]:
    height, width = depth_m.shape
    x1, y1, x2, y2 = np.asarray(box, dtype=float).reshape(-1)[:4]
    x1, x2 = sorted((int(np.floor(x1)), int(np.ceil(x2))))
    y1, y2 = sorted((int(np.floor(y1)), int(np.ceil(y2))))
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None, 0
    crop = depth_m[y1:y2, x1:x2]
    valid = np.isfinite(crop) & (crop >= min_depth_m) & (crop <= max_depth_m)
    if int(valid.sum()) < 20:
        return None, int(valid.sum())
    rows, cols = np.nonzero(valid)
    z = crop[valid].astype(np.float64)
    u = cols.astype(np.float64) + x1
    v = rows.astype(np.float64) + y1
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    camera_points = np.stack(((u - cx) * z / fx, (v - cy) * z / fy, z), axis=1)
    homogeneous = np.concatenate(
        (camera_points, np.ones((camera_points.shape[0], 1), dtype=np.float64)),
        axis=1,
    )
    world_points = (np.asarray(camera_pose, dtype=np.float64) @ homogeneous.T).T[:, :3]
    center = np.median(world_points, axis=0)
    return center.astype(float).tolist(), int(valid.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gsa-root", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--min-depth-m", type=float, default=0.25)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    args = parser.parse_args()

    sys.path.insert(0, str(args.gsa_root.expanduser().resolve()))
    from groundingdino.util.inference import Model

    source = json.loads(args.input.expanduser().read_text(encoding="utf-8"))
    frames_payload = json.loads(args.frame_manifest.expanduser().read_text(encoding="utf-8"))
    episode = Path(frames_payload["episode_dir"])
    frames = list(frames_payload["frames"])
    model = Model(
        model_config_path=str(args.model_config.expanduser().resolve()),
        model_checkpoint_path=str(args.model_checkpoint.expanduser().resolve()),
        device=args.device,
    )

    refined_queries: dict[str, Any] = {}
    for query, result in (source.get("queries") or {}).items():
        refined = dict(result)
        obs_id = result.get("selected_observation_id")
        if not result.get("present") or obs_id is None:
            refined["present"] = False
            refined["center"] = None
            refined_queries[query] = refined
            continue
        frame_offset = int(obs_id) - 1
        if frame_offset < 0 or frame_offset >= len(frames):
            refined["present"] = False
            refined["center"] = None
            refined["detector_error"] = "selected observation is outside frame manifest"
            refined_queries[query] = refined
            continue
        frame = frames[frame_offset]
        rgb_path = resolve(episode, frame["rgb_path"])
        image_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"failed to read {rgb_path}")
        detections = model.predict_with_classes(
            image=image_bgr,
            classes=[str(query)],
            box_threshold=float(args.box_threshold),
            text_threshold=float(args.text_threshold),
        )
        candidates = sorted(
            (
                (float(confidence), np.asarray(box, dtype=float))
                for confidence, box in zip(detections.confidence, detections.xyxy)
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        refined["grounding_dino_candidates"] = [
            {"confidence": confidence, "xyxy": box.astype(float).tolist()}
            for confidence, box in candidates
        ]
        if not candidates:
            refined["present"] = False
            refined["center"] = None
            refined_queries[query] = refined
            continue
        confidence, box = candidates[0]
        depth_mm = cv2.imread(
            str(resolve(episode, frame["depth_path"])),
            cv2.IMREAD_UNCHANGED,
        )
        if depth_mm is None:
            raise RuntimeError(f"failed to read depth for observation {obs_id}")
        intrinsics = np.load(resolve(episode, frame["intrinsics_path"]))
        camera_pose = np.load(resolve(episode, frame["camera_pose_path"]))
        center, valid_pixels = project_box_center(
            np.asarray(depth_mm, dtype=np.float32) / 1000.0,
            intrinsics,
            camera_pose,
            box,
            min_depth_m=float(args.min_depth_m),
            max_depth_m=float(args.max_depth_m),
        )
        refined["grounding_dino_selected_confidence"] = confidence
        refined["grounding_dino_selected_xyxy"] = box.astype(float).tolist()
        refined["grounding_dino_valid_depth_pixels"] = valid_pixels
        refined["center"] = center
        refined["present"] = center is not None
        refined_queries[query] = refined

    output = dict(source)
    output["fidelity"] = "adapted_official_backend"
    output["variant"] = (
        "official_mask_siglip_plus_qwen_vl_topk_rerank_plus_"
        "groundingdino_rgbd_backprojection"
    )
    output["official_gpt4o_yoloe_equivalence_claimed"] = False
    output["detector_backend"] = {
        "name": "GroundingDINO",
        "config": str(args.model_config.expanduser().resolve()),
        "checkpoint": str(args.model_checkpoint.expanduser().resolve()),
        "box_threshold": float(args.box_threshold),
        "text_threshold": float(args.text_threshold),
    }
    output["queries"] = refined_queries
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
